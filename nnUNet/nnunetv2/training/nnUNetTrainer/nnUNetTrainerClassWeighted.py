import contextlib
import json
import os
from typing import Iterable, List, Optional

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerEnhancedAdamw import nnUNetTrainerEnhancedAdamw
from nnunetv2.utilities.helpers import dummy_context

try:
    from torch._functorch import config as functorch_config
except ImportError:  # pragma: no cover - optional dependency
    functorch_config = None


class nnUNetTrainerClassWeighted(nnUNetTrainerEnhancedAdamw):
    """Trainer with per-class gradient logging and configurable CE class weights."""

    CE_LOSS_WEIGHT: float = 1
    DICE_LOSS_WEIGHT: float = 1
    DEFAULT_CLASS_GRAD_LOG_EVERY: int = 50

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda'), gpu_augmentation: bool = True):
        super().__init__(plans, configuration, fold, dataset_json, device=device, gpu_augmentation=gpu_augmentation)

        self.initial_lr = 0.0001

        self.enable_class_grad_logging: bool = True
        self.class_grad_log_every: int = self.DEFAULT_CLASS_GRAD_LOG_EVERY
        self._global_train_iter: int = 0

        self._user_class_weights: Optional[List[float]] = self._resolve_class_weights()
        if self._user_class_weights is not None:
            self.print_to_log_file(f"[class_weights] Using {self._user_class_weights}")

    # -------------------------------------------------------------------------
    # configuration helpers
    # -------------------------------------------------------------------------
    def set_class_grad_logging(self, enabled: bool, every: Optional[int] = None) -> None:
        self.enable_class_grad_logging = bool(enabled)
        if every is not None:
            self.class_grad_log_every = max(1, int(every))

    def set_class_weights(self, weights: Optional[Iterable[float]]) -> None:
        if weights is None:
            self._user_class_weights = None
        else:
            self._user_class_weights = [float(w) for w in weights]
        self.print_to_log_file(f"[class_weights] Updated to {self._user_class_weights}")

    # -------------------------------------------------------------------------
    # core overrides
    # -------------------------------------------------------------------------
    def _resolve_class_weights(self) -> Optional[List[float]]:
        # 1) environment variable takes precedence
        env_value = os.environ.get('NNUNET_CLASS_WEIGHTS')
        if env_value:
            candidate = self._parse_weight_sequence(env_value)
            if candidate is not None:
                return candidate
            self.print_to_log_file(f"[class_weights] Could not parse NNUNET_CLASS_WEIGHTS='{env_value}'")

        # 2) dataset json field (either list or dict)
        dataset_value = self.dataset_json.get('class_weights')
        if dataset_value is not None:
            if isinstance(dataset_value, dict):
                try:
                    sorted_items = sorted(dataset_value.items(), key=lambda kv: int(kv[0]))
                except ValueError:
                    sorted_items = sorted(dataset_value.items(), key=lambda kv: kv[0])
                return [float(v) for _, v in sorted_items]
            if isinstance(dataset_value, (list, tuple)):
                return [float(v) for v in dataset_value]

        # 3) plans entry (same format as dataset)
        plans_value = self.plans_manager.plans.get('class_weights') if hasattr(self.plans_manager, 'plans') else None
        if plans_value is not None:
            if isinstance(plans_value, dict):
                try:
                    sorted_items = sorted(plans_value.items(), key=lambda kv: int(kv[0]))
                except ValueError:
                    sorted_items = sorted(plans_value.items(), key=lambda kv: kv[0])
                return [float(v) for _, v in sorted_items]
            if isinstance(plans_value, (list, tuple)):
                return [float(v) for v in plans_value]

        return None

    @staticmethod
    def _parse_weight_sequence(raw: str) -> Optional[List[float]]:
        for delimiter in [';', ' ']:
            raw = raw.replace(delimiter, ',')
        tokens = [tok.strip() for tok in raw.split(',') if tok.strip()]
        if not tokens:
            return None
        try:
            return [float(tok) for tok in tokens]
        except ValueError:
            return None

    def _get_class_weight_tensor(self) -> Optional[torch.Tensor]:
        if self._user_class_weights is None or self.label_manager.has_regions:
            return None
        expected = len(self.label_manager.all_labels)
        if len(self._user_class_weights) != expected:
            self.print_to_log_file(
                f"[class_weights] Length mismatch. Expected {expected}, got {len(self._user_class_weights)}. Ignoring.")
            return None
        weight_tensor = torch.tensor(self._user_class_weights, dtype=torch.float32, device=self.device)
        return weight_tensor

    def _build_loss(self):
        ce_kwargs = {}
        weight_tensor = self._get_class_weight_tensor()
        if weight_tensor is not None:
            ce_kwargs['weight'] = weight_tensor

        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss(
                {},
                {'batch_dice': self.configuration_manager.batch_dice,
                 'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                weight_ce=self.CE_LOSS_WEIGHT,
                weight_dice=self.DICE_LOSS_WEIGHT,
                use_ignore_label=self.label_manager.ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss
            )
        else:
            loss = DC_and_CE_loss(
                {'batch_dice': self.configuration_manager.batch_dice,
                 'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp},
                ce_kwargs,
                weight_ce=self.CE_LOSS_WEIGHT,
                weight_dice=self.DICE_LOSS_WEIGHT,
                ignore_label=self.label_manager.ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss
            )

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss

    def _functorch_context(self):
        if functorch_config is not None:
            return functorch_config.patch(donated_buffer=False)
        return contextlib.nullcontext()

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            loss_value = self.loss(output, target)

        self._global_train_iter += 1
        if (self.enable_class_grad_logging and
                (self._global_train_iter % self.class_grad_log_every == 0) and
                (not self.is_ddp or self.local_rank == 0)):
            try:
                logits = output[0] if isinstance(output, (list, tuple)) else output
                grad_context = self._functorch_context()
                with grad_context:
                    grad_logits = torch.autograd.grad(loss_value, logits, retain_graph=True, allow_unused=False)[0]

                class_grad_norms = {}
                with torch.no_grad():
                    num_classes = grad_logits.shape[1]
                for cls_idx in range(num_classes):
                    grad_context = self._functorch_context()
                    with grad_context:
                        g_c = torch.zeros_like(grad_logits)
                        g_c[:, cls_idx] = grad_logits[:, cls_idx]

                        self.network.zero_grad(set_to_none=True)
                        logits.backward(gradient=g_c, retain_graph=True)

                    total_sq = 0.0
                    for param in self.network.parameters():
                        if param.grad is not None:
                            total_sq += float(param.grad.detach().float().norm(2).item() ** 2)
                    class_grad_norms[int(cls_idx)] = float(total_sq ** 0.5)

                self.optimizer.zero_grad(set_to_none=True)
                self.print_to_log_file('[class_grad] iter=%d norms=%s' % (
                    self._global_train_iter, json.dumps(class_grad_norms)))
            except Exception as exc:  # pragma: no cover - diagnostics only
                self.optimizer.zero_grad(set_to_none=True)
                self.print_to_log_file(f'[class_grad] logging failed at iter {self._global_train_iter}: {exc}')

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss_value).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss_value.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {'loss': loss_value.detach().cpu().numpy()}
