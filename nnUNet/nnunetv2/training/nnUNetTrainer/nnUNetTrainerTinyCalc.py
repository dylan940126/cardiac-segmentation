from typing import Union, Tuple, List

import numpy as np
import torch
from torch import distributed as dist
from torch.optim import AdamW
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_probabilisticOversampling import nnUNetTrainer_probabilisticOversampling
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.network_architecture.ricau_unet import RICAUNet2D
from nnunetv2.training.loss.custom_edge_loss import Tversky_and_EdgeWeightedCE_loss

# Imports for Data Augmentation
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.nnunet.random_binary_operator import ApplyRandomBinaryOperatorTransform
from batchgeneratorsv2.transforms.nnunet.remove_connected_components import \
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform


class nnUNetTrainerTinyCalc(nnUNetTrainer_probabilisticOversampling):
    """
    Combined Trainer for Tiny Calcification Segmentation:
    1. Base: nnUNetTrainer_probabilisticOversampling (Handles class imbalance).
    2. Architecture: RICAUNet2D (Better feature extraction).
    3. Optimizer: AdamW + PolyLRScheduler (Robust optimization).
    4. Loss: Tversky (alpha=0.3, beta=0.7) + EdgeWeightedCE.
       - Tversky emphasizes Recall for small objects.
       - EdgeWeightedCE focuses on boundaries with dynamic weight schedule.
    5. Oversampling: 60% Foreground.
    6. Augmentation: Enhanced (Rotation 0.3, Noise 0.15, LowRes 0.3).
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda'), gpu_augmentation=True):
        super().__init__(plans, configuration, fold, dataset_json, device, gpu_augmentation=gpu_augmentation)
        
        # --- Optimization Settings (from CalcFocused) ---
        self.initial_lr = 1e-4
        self.weight_decay = 1e-4
        self.num_epochs = 300
        
        # --- Oversampling Strategy (Combined) ---
        self.oversample_foreground_percent = 0.6 
        self.probabilistic_oversampling = True
        
        # --- Edge Weight Schedule (from EdgeFocused) ---
        self.warmup_start_epoch = 50
        self.warmup_end_epoch = 150
        self.target_edge_weight = 20.0
        self._last_applied_edge_weight = None
        
        self.print_to_log_file(f"[Init] oversample_foreground_percent set to {self.oversample_foreground_percent}")

    def build_network_architecture(
        self,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> torch.nn.Module:
        # Use RICAUNet2D (from CalcFocused)
        model = RICAUNet2D(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            features=(32, 64, 128, 256, 512),
            deep_supervision=enable_deep_supervision,
        )
        return model
    
    def configure_optimizers(self):
        # Use AdamW (from CalcFocused)
        optimizer = AdamW(self.network.parameters(),
                          lr=self.initial_lr,
                          weight_decay=self.weight_decay,
                          amsgrad=True)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def _build_loss(self):
        # Use Tversky + Edge Weighted CE (from EdgeFocused)
        loss = Tversky_and_EdgeWeightedCE_loss(
            tversky_kwargs={'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp, 'alpha': 0.3, 'beta': 0.7},
            ce_kwargs={'edge_weight': 1.0, 'kernel_size': 3},
            weight_tversky=1,
            weight_ce=1,
            ignore_label=self.label_manager.ignore_label if self.label_manager.has_ignore_label else None
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            
            # Enhanced Multi-scale Loss Weighting (Steeper decay 1/3^i)
            weights = np.array([1 / (3 ** i) for i in range(len(deep_supervision_scales))])
            
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)

        return loss

    def _set_batch_size_and_oversample(self):
        """Override to ensure our custom oversample percent is used and logged."""
        if not self.is_ddp:
            self.batch_size = self.configuration_manager.batch_size
        else:
            world_size = dist.get_world_size()
            my_rank = dist.get_rank()
            global_batch_size = self.configuration_manager.batch_size
            assert global_batch_size >= world_size, 'Cannot run DDP if the batch size is smaller than the number of GPUs.'
            batch_size_per_GPU = [global_batch_size // world_size] * world_size
            batch_size_per_GPU = [batch_size_per_GPU[i] + 1
                                  if (batch_size_per_GPU[i] * world_size + i) < global_batch_size
                                  else batch_size_per_GPU[i]
                                  for i in range(len(batch_size_per_GPU))]
            assert sum(batch_size_per_GPU) == global_batch_size
            self.batch_size = batch_size_per_GPU[my_rank]
        
        self.print_to_log_file(f"[BatchCfg] rank={dist.get_rank() if self.is_ddp else 0} batch_size={self.batch_size} oversample_fg={self.oversample_foreground_percent}")

    # ---- Scheduling Helpers (from EdgeFocused) ----
    def _get_scheduled_edge_weight(self, epoch: int) -> float:
        start_weight = 1.0
        if epoch < self.warmup_start_epoch:
            return start_weight
        elif epoch >= self.warmup_end_epoch:
            return self.target_edge_weight
        else:
            progress = (epoch - self.warmup_start_epoch) / (self.warmup_end_epoch - self.warmup_start_epoch)
            return start_weight + progress * (self.target_edge_weight - start_weight)

    def _apply_edge_weight(self, weight: float):
        loss_obj = self.loss
        if isinstance(loss_obj, DeepSupervisionWrapper):
            loss_obj = loss_obj.loss
            
        if hasattr(loss_obj, 'ce') and hasattr(loss_obj.ce, 'edge_weight'):
            if self._last_applied_edge_weight is None or abs(self._last_applied_edge_weight - weight) > 1e-3:
                loss_obj.ce.edge_weight = weight
                self.print_to_log_file(f"[Epoch {self.current_epoch}] Updating Edge Weight to {weight:.2f}")
                self._last_applied_edge_weight = weight

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        # Apply edge weight schedule
        w = self._get_scheduled_edge_weight(self.current_epoch)
        self._apply_edge_weight(w)

    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        # Enhanced Augmentations (from CalcFocused)
        transforms = []
        if do_dummy_2d_data_aug:
            ignore_axes = (0,)
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
            ignore_axes = None
            
        # Enhanced Rotation: Probability increased to 0.3
        transforms.append(
            SpatialTransform(
                patch_size_spatial, patch_center_dist_from_border=0, random_crop=False, p_elastic_deform=0,
                p_rotation=0.3, 
                rotation=rotation_for_DA, p_scaling=0.2, scaling=(0.7, 1.4), p_synchronize_scaling_across_axes=1,
                bg_style_seg_sampling=False
            )
        )

        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())

        # Enhanced Gaussian Noise: Variance (0, 0.2), Prob 0.15
        transforms.append(RandomTransform(
            GaussianNoiseTransform(
                noise_variance=(0, 0.2),
                p_per_channel=1,
                synchronize_channels=True
            ), apply_probability=0.15
        ))
        
        transforms.append(RandomTransform(
            GaussianBlurTransform(
                blur_sigma=(0.5, 1.),
                synchronize_channels=False,
                synchronize_axes=False,
                p_per_channel=0.5, benchmark=True
            ), apply_probability=0.2
        ))
        transforms.append(RandomTransform(
            MultiplicativeBrightnessTransform(
                multiplier_range=BGContrast((0.75, 1.25)),
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        transforms.append(RandomTransform(
            ContrastTransform(
                contrast_range=BGContrast((0.75, 1.25)),
                preserve_range=True,
                synchronize_channels=False,
                p_per_channel=1
            ), apply_probability=0.15
        ))
        
        # Enhanced Low Resolution: Scale (0.7, 1), Prob 0.3
        transforms.append(RandomTransform(
            SimulateLowResolutionTransform(
                scale=(0.7, 1),
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=ignore_axes,
                allowed_channels=None,
                p_per_channel=0.5
            ), apply_probability=0.3
        ))
        
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=1,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.1
        ))
        transforms.append(RandomTransform(
            GammaTransform(
                gamma=BGContrast((0.7, 1.5)),
                p_invert_image=0,
                synchronize_channels=False,
                p_per_channel=1,
                p_retain_stats=1
            ), apply_probability=0.3
        ))
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(
                MirrorTransform(
                    allowed_axes=mirror_axes
                )
            )

        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(
                apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                channel_idx_in_seg=0,
                set_outside_to=0,
            ))

        transforms.append(
            RemoveLabelTansform(-1, 0)
        )
        if is_cascaded:
            assert foreground_labels is not None, 'We need foreground_labels for cascade augmentations'
            transforms.append(
                MoveSegAsOneHotToDataTransform(
                    source_channel_idx=1,
                    all_labels=foreground_labels,
                    remove_channel_from_source=True
                )
            )
            transforms.append(
                RandomTransform(
                    ApplyRandomBinaryOperatorTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        strel_size=(1, 8),
                        p_per_label=1
                    ), apply_probability=0.4
                )
            )
            transforms.append(
                RandomTransform(
                    RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                        channel_idx=list(range(-len(foreground_labels), 0)),
                        fill_with_other_class_p=0,
                        dont_do_if_covers_more_than_x_percent=0.15,
                        p_per_label=1
                    ), apply_probability=0.2
                )
            )

        if regions is not None:
            transforms.append(
                ConvertSegmentationToRegionsTransform(
                    regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                    channel_in_seg=0
                )
            )

        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))

        return ComposeTransforms(transforms)
