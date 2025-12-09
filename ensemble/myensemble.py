import os
import pickle
import itertools
import numpy as np
import nibabel as nib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

def _ensemble_single_case_weighted(args):
    case_identifier, folders, output_dir, weights = args
    
    try:
        sum_probs = None  # 改用累加方式，節省記憶體
        ref_affine = None
        ref_header = None
        ref_shape = None
        
        # 1. 讀取每個模型的機率圖
        for m_idx, folder in enumerate(folders):
            npz_path = Path(folder) / f"{case_identifier}.npz"
            
            if not npz_path.exists():
                return f"Skip {case_identifier}: Missing .npz in {folder}"
                
            # Load .npz
            d = np.load(npz_path)
            if 'probabilities' in d:
                p = d['probabilities']
            elif 'softmax' in d:
                p = d['softmax']
            else:
                p = d[list(d.keys())[0]]
                
            # 讀取幾何資訊 (只讀一次)
            if ref_affine is None:
                nii_path = Path(folder) / f"{case_identifier}.nii.gz"
                if nii_path.exists():
                    img = nib.load(str(nii_path))
                    ref_affine = img.affine
                    ref_header = img.header
                    ref_shape = img.shape
            
            # 2. 應用權重
            if weights is not None:
                w = np.array(weights[m_idx])
                if len(w) != p.shape[0]:
                    return f"Error {case_identifier}: Model {m_idx} has {p.shape[0]} classes but weights have {len(w)}"
                
                w_reshaped = w.reshape((-1,) + (1,) * (p.ndim - 1))
                p = p * w_reshaped
            
            # 3. 累加 (Incremental Summation)
            if sum_probs is None:
                sum_probs = p
            else:
                sum_probs += p
            
            # 關鍵：馬上釋放記憶體
            del p
            del d
            
        if sum_probs is None:
            return f"Error {case_identifier}: No probabilities loaded"
            
        # 4. Argmax 取得最終 Label
        seg = np.argmax(sum_probs, axis=0).astype(np.uint8)
        
        # 5. 檢查並修正維度 (Fix Shape Mismatch)
        # nnUNet .npz 通常是 (Z, Y, X) 或 (C, Z, Y, X)，而 nibabel 讀取 NIfTI 是 (X, Y, Z)
        # 如果維度不一致，嘗試 transpose
        if ref_shape is not None and seg.shape != ref_shape:
            # 嘗試 transpose(2, 1, 0) -> ZYX to XYZ (最常見情況)
            if seg.transpose(2, 1, 0).shape == ref_shape:
                seg = seg.transpose(2, 1, 0)
            else:
                # 若 transpose(2, 1, 0) 也不對，嘗試所有排列組合 (防呆)
                found = False
                for perm in itertools.permutations(range(3)):
                    if seg.transpose(perm).shape == ref_shape:
                        seg = seg.transpose(perm)
                        found = True
                        break
                if not found:
                    return f"Error {case_identifier}: Shape mismatch. Seg: {seg.shape}, Ref: {ref_shape}"

        # 6. 儲存
        if ref_affine is None:
            return f"Error {case_identifier}: Could not determine geometry (missing .nii.gz)"
            
        out_img = nib.Nifti1Image(seg, ref_affine, ref_header)
        out_path = Path(output_dir) / f"{case_identifier}.nii.gz"
        nib.save(out_img, str(out_path))
        
        return f"Ensembled {case_identifier}"

    except Exception as e:
        return f"Error processing {case_identifier}: {str(e)}"

def ensemble_weighted(folders, output_dir, weights=None, num_workers=None):
    """
    Args:
        folders: list of paths to model prediction folders (must contain .npz)
        output_dir: output path
        weights: list of lists, weights[model_idx][class_idx]. If None, use equal weights (1.0).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 找出所有資料夾中都有的 case
    first_folder = Path(folders[0])
    cases = [f.stem for f in first_folder.glob("*.npz")]
    
    if not cases:
        print(f"No .npz files found in {first_folder}. Please ensure you ran inference with --save_probabilities.")
        return

    # 自動調整 worker 數量
    if num_workers is None:
        default_workers = (os.cpu_count() or 1) // 2
        num_workers = min(4, default_workers)
        num_workers = max(1, num_workers)
        
    print(f"Ensembling {len(cases)} cases from {len(folders)} models...")
    print(f"Workers: {num_workers} (Reduced to prevent OOM)")
    
    if weights:
        # 自動 Normalize 權重，確保每個 Class 的權重總和為 1
        w_arr = np.array(weights)
        if w_arr.shape[0] != len(folders):
             print(f"Warning: Number of weight lists ({w_arr.shape[0]}) does not match number of folders ({len(folders)}).")
        
        col_sums = w_arr.sum(axis=0)
        col_sums[col_sums == 0] = 1.0
        
        w_norm = w_arr / col_sums
        weights = w_norm.tolist()
        
        print(f"Using Normalized weights (columns sum to 1):\n{np.array2string(w_norm, precision=3, separator=', ')}")
    else:
        print("Using equal weights (sum).")

    task_args = [(c, folders, output_dir, weights) for c in cases]
    
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        futures = {ex.submit(_ensemble_single_case_weighted, a): a[0] for a in task_args}
        for fut in as_completed(futures):
            print(fut.result())
            
    print("Ensemble complete.")



# ===== 使用範例 =====
# 假設有兩個模型的預測結果資料夾
model_folders = [
    "/nfs/home/dylan0126/project1/nnUNet_results/Dataset001_MyDataset/nnUNetTrainer__nnUNetPlans__3d_fullres/predict01234all",
    "/nfs/home/dylan0126/project1/nnUNet_results/Dataset001_MyDataset/fullres_cascade_full",
    "/nfs/home/dylan0126/project1/nnUNet_results/Dataset001_MyDataset/nnUNetTrainerClassWeighted__nnUNetPlans__3d_fullres/predict01234all",
    "/nfs/home/dylan0126/project1/nnUNet_results/Dataset101_cardiac/nnUNetTrainerEdgeFocusedTversky__nnUNetPlans__3d_fullres/predict01234all"
]

# 設定權重：假設有 4 個類別 (0: Background, 1: Label1, 2: Label2, 3: Label3)
ensemble_weights = [
    [1.0, 0.272, 0.412, 0.2],
    [1.0, 0.144, 0.082, 0.2],
    [1.0, 0.127, 0.166, 0.4],
    [1.0, 0.457, 0.34, 0.2],
]

output_folder = "/nfs/home/dylan0126/project1/ensemble/ensembled-fullres+cascade+nnUNetTrainerClassWeighted+nnUNetTrainerEdgeFocusedTversky(Nelder-Mead less cal)"

# 執行 (請修改路徑後取消註解)
ensemble_weighted(model_folders, output_folder, weights=ensemble_weights, num_workers=16)