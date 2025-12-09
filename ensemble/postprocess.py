import os
import numpy as np
import SimpleITK as sitk
from skimage.measure import label
from skimage.morphology import convex_hull_image
import argparse
import multiprocessing
from functools import partial
import time
import sys

def keep_largest_component_for_label(segmentation, target_label=1, debug_prefix="", method="2.5d"):
    """
    對特定 label:
    1. 找到最大連通區域
    2. 計算該區域的凸包 (Convex Hull)
    3. 保留位於凸包內的所有原始 label 像素 (即使它們不連通)
    
    Args:
        segmentation: 多類別分割影像 (可包含 0, 1, 2, 3, ...)
        target_label: 要進行處理的 label (預設為 1)
        debug_prefix: 用於 debug 輸出的前綴 (例如檔名)
        method: '3d' (全 3D 凸包, 較慢) 或 '2.5d' (逐層 2D 凸包, 較快)
    
    Returns:
        處理後的分割影像
    """
    t0 = time.time()
    if debug_prefix:
        print(f"[{debug_prefix}] Start processing... Method: {method}", flush=True)

    # 建立輸出陣列,先複製原始資料
    result = segmentation.copy()
    
    # 只處理目標 label
    target_mask = (segmentation == target_label).astype(int)
    
    # 如果目標 label 不存在,直接返回原始影像
    if target_mask.sum() == 0:
        if debug_prefix:
            print(f"[{debug_prefix}] No target label found. Skipped.", flush=True)
        return result
    
    # 標記連通區域
    if debug_prefix:
        print(f"[{debug_prefix}] Labeling connected components...", flush=True)
    # connectivity=3 代表 26-connectivity (3D),即包括對角線相鄰
    labeled_seg, num_features = label(target_mask, return_num=True, connectivity=3)
    
    if num_features == 0:
        return result
    
    # 計算每個區域的大小
    component_sizes = np.bincount(labeled_seg.ravel())
    component_sizes[0] = 0  # 忽略背景 (Label 0)
    
    # 找到最大的區域
    largest_component_label = component_sizes.argmax()
    
    # 取得最大連通區域的 mask
    largest_component_mask = (labeled_seg == largest_component_label)
    
    # 計算最大連通區域的凸包 (Convex Hull)
    try:
        # 優化: 先裁切出 ROI (Region of Interest) 再計算凸包，大幅減少計算量
        if debug_prefix:
            print(f"[{debug_prefix}] Calculating ROI...", flush=True)
        coords = np.argwhere(largest_component_mask)
        if coords.size == 0:
             return result
             
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0) + 1
        
        if debug_prefix:
            print(f"[{debug_prefix}] ROI size: {z_max-z_min}x{y_max-y_min}x{x_max-x_min}", flush=True)
        
        # 提取 ROI
        roi_mask = largest_component_mask[z_min:z_max, y_min:y_max, x_min:x_max]
        
        # 計算凸包
        if method == "3d":
            if debug_prefix:
                print(f"[{debug_prefix}] Calculating 3D Convex Hull on ROI...", flush=True)
            roi_hull = convex_hull_image(roi_mask)
            
        else: # 2.5d (slice-by-slice)
            if debug_prefix:
                print(f"[{debug_prefix}] Calculating 2.5D (Slice-by-Slice) Convex Hull...", flush=True)
            
            roi_hull = np.zeros_like(roi_mask, dtype=bool)
            depth = roi_mask.shape[0]
            
            for z in range(depth):
                slice_mask = roi_mask[z, :, :]
                if np.any(slice_mask):
                    try:
                        roi_hull[z, :, :] = convex_hull_image(slice_mask)
                    except Exception:
                        # 如果 2D 凸包失敗 (例如只有一個點)，保留原樣
                        roi_hull[z, :, :] = slice_mask
                
                # 顯示進度
                if debug_prefix and (z + 1) % 10 == 0:
                     print(f"[{debug_prefix}] Slice {z+1}/{depth} done", flush=True)

        if debug_prefix:
            print(f"[{debug_prefix}] Convex Hull done. Restoring...", flush=True)

        # 將 ROI 凸包放回原尺寸 mask
        hull_mask = np.zeros_like(largest_component_mask, dtype=bool)
        hull_mask[z_min:z_max, y_min:y_max, x_min:x_max] = roi_hull
        
        # 先清除所有目標 label 的像素
        result[segmentation == target_label] = 0
        
        # 保留凸包內的原始目標 label (即原始 mask 與凸包的交集)
        # 這樣可以保留那些雖然不連通但位於主要區域(凸包)內的部分
        mask_to_keep = (target_mask.astype(bool)) & hull_mask
        result[mask_to_keep] = target_label
        
    except Exception as e:
        print(f"[{debug_prefix}] Warning: Convex hull computation failed ({e}). Falling back to largest component only.", flush=True)
        # Fallback: 只保留最大連通區域
        result[segmentation == target_label] = 0
        result[largest_component_mask] = target_label
    
    if debug_prefix:
        print(f"[{debug_prefix}] Finished in {time.time() - t0:.2f}s", flush=True)
    return result

def process_single_file(filename, input_dir, output_dir, target_label, method):
    """
    處理單個檔案的函數，用於多進程調用
    """
    src_path = os.path.join(input_dir, filename)
    dst_path = os.path.join(output_dir, filename)
    
    print(f"Processing {filename}...", flush=True)
    
    try:
        # Read
        img = sitk.ReadImage(src_path)
        arr = sitk.GetArrayFromImage(img)
        
        # Process (LCC + Convex Hull for target label only)
        # debug_prefix="" disables detailed logging
        cleaned_arr = keep_largest_component_for_label(arr, target_label=target_label, debug_prefix="", method=method)
        
        # Save
        cleaned_img = sitk.GetImageFromArray(cleaned_arr.astype(np.uint8))
        cleaned_img.CopyInformation(img)
        sitk.WriteImage(cleaned_img, dst_path)
        return f"Success: {filename}"
    except Exception as e:
        return f"Error processing {filename}: {str(e)}"

def process_masks(input_dir, output_dir, target_label=1, num_workers=None, method="2.5d"):
    """
    Process all NIfTI files in input_dir and save to output_dir.
    Currently implements: Keep Largest Connected Component for specific label.
    
    Args:
        input_dir: 輸入目錄
        output_dir: 輸出目錄
        target_label: 要進行最大連通區域處理的 label (預設為 1)
        num_workers: 並行處理的進程數 (預設為 None，即使用 CPU 核心數)
        method: '3d' or '2.5d'
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    files = [f for f in os.listdir(input_dir) if f.endswith('.nii.gz') and not f.startswith('.')]
    
    print(f"Found {len(files)} files in {input_dir}")
    print(f"將對 label {target_label} 進行處理: 保留最大連通區域之凸包內的內容 (Method: {method})")
    
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()
    
    print(f"Using {num_workers} workers for processing.")
    
    # 使用 partial 固定部分參數
    process_func = partial(process_single_file, input_dir=input_dir, output_dir=output_dir, target_label=target_label, method=method)
    
    # 使用 multiprocessing.Pool 進行並行處理
    with multiprocessing.Pool(processes=num_workers) as pool:
        results = pool.map(process_func, files)
        
    # 打印結果摘要
    for res in results:
        if res.startswith("Error"):
            print(res)

    print("Done! Processed masks are ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-process Segmentation Masks (LCC for specific label)")
    parser.add_argument("-i", "--input_dir", required=True, help="Input directory containing raw predictions")
    parser.add_argument("-o", "--output_dir", required=True, help="Output directory for processed masks")
    parser.add_argument("-l", "--target_label", type=int, default=1, 
                        help="Target label to apply largest connected component (default: 1)")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="Number of worker processes (default: CPU count)")
    parser.add_argument("-m", "--method", type=str, default="2.5d", choices=["3d", "2.5d"],
                        help="Convex hull method: '3d' (full 3D hull, slow) or '2.5d' (slice-by-slice 2D hull, fast). Default: 2.5d")
    
    args = parser.parse_args()
    
    process_masks(args.input_dir, args.output_dir, target_label=args.target_label, num_workers=args.workers, method=args.method)