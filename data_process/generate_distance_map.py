import SimpleITK as sitk
import numpy as np
from scipy.ndimage import distance_transform_edt
import os
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def process_file_wrapper(args):
    """
    多進程用的包裝函式，用來解包參數並呼叫 process_file
    """
    input_path, output_path, target_label = args
    try:
        process_file(input_path, output_path, target_label)
        return None
    except Exception as e:
        return f"處理 {input_path} 時發生錯誤: {e}"

def process_file(input_path, output_path, target_label=2):
    """
    將分割 mask 轉換為 Signed Distance Map (SDM)。
    
    Args:
        input_path: 輸入的 NIfTI 分割檔案路徑 (.nii.gz)
        output_path: 輸出的距離圖檔案路徑
        target_label: 要轉換的目標類別 (預設為 2，即 Valve)
    """
    print(f"正在讀取: {input_path}")
    img = sitk.ReadImage(input_path)
    arr = sitk.GetArrayFromImage(img)
    
    # 檢查是否有該類別
    if target_label not in arr:
        print(f"警告: 在影像中找不到 Label {target_label}，將輸出全正值的距離圖。")
        # 如果沒有該類別，整個圖都是背景，距離無限大(或很大)
        # 這裡簡單處理：假設整個空間都是背景
        mask = np.zeros_like(arr)
    else:
        # 提取目標類別的 Binary Mask (0 或 1)
        mask = (arr == target_label).astype(float)

    print(f"正在計算 Label {target_label} 的距離圖...")
    
    # 計算 Signed Distance Map (SDM)
    # distance_transform_edt 計算的是「到最近的 0 的距離」
    
    # 1. 計算「內部像素」到邊界的距離 (在 mask 內部為正，外部為 0)
    #    我們對 mask 做 edt，得到的是內部點到背景的距離
    dist_inside = distance_transform_edt(mask)
    
    # 2. 計算「外部像素」到邊界的距離 (在 mask 外部為正，內部為 0)
    #    我們對 (1-mask) 做 edt，得到的是外部點到前景的距離
    dist_outside = distance_transform_edt(1 - mask)
    
    # 3. 結合兩者產生 Signed Distance Map
    #    慣例 A (Boundary Loss 常用): 內部為負，外部為正，邊界為 0
    #    sdf = dist_outside - dist_inside
    #    
    #    這樣做的好處是：
    #    - 數值越小(越負)代表越核心
    #    - 數值越大(越正)代表離目標越遠
    #    - 0 代表邊界
    sdf = dist_outside - dist_inside

    # 將 numpy array 轉回 SimpleITK Image
    sdf_img = sitk.GetImageFromArray(sdf)
    sdf_img.CopyInformation(img)
    
    print(f"正在儲存: {output_path}")
    sitk.WriteImage(sdf_img, output_path)
    # print("完成！") # 移除這行以減少多進程時的雜訊

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="將 Segmentation Mask 轉換為 Signed Distance Map")
    parser.add_argument("-i", "--input", required=True, help="輸入的 NIfTI 分割檔路徑或資料夾")
    parser.add_argument("-o", "--output", required=True, help="輸出的 NIfTI 距離圖路徑或資料夾")
    parser.add_argument("-l", "--label", type=int, default=2, help="要轉換的 Label ID (預設為 2)")
    parser.add_argument("-w", "--workers", type=int, default=None, help="平行處理的執行緒數量 (預設為 CPU 核心數)")
    
    args = parser.parse_args()
    
    if os.path.isdir(args.input):
        # 批次處理模式
        input_dir = args.input
        output_dir = args.output
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"已建立輸出資料夾: {output_dir}")
            
        # 搜尋 .nii.gz 或 .nii 檔案
        files = [f for f in os.listdir(input_dir) if f.endswith(('.nii.gz', '.nii'))]
        files.sort()
        print(f"找到 {len(files)} 個 NIfTI 檔案，準備開始處理...")
        
        # 準備任務列表
        tasks = []
        for f in files:
            in_path = os.path.join(input_dir, f)
            out_path = os.path.join(output_dir, f)
            tasks.append((in_path, out_path, args.label))
            
        # 使用 ProcessPoolExecutor 進行平行處理
        # 如果 args.workers 為 None，預設會使用所有可用的 CPU 核心
        max_workers = args.workers if args.workers else multiprocessing.cpu_count()
        print(f"啟動 {max_workers} 個執行緒進行平行運算...")
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(process_file_wrapper, tasks))
            
        # 檢查錯誤
        errors = [r for r in results if r is not None]
        if errors:
            print(f"\n完成，但有 {len(errors)} 個錯誤:")
            for err in errors:
                print(err)
        else:
            print(f"\n全部 {len(files)} 個檔案處理完成！")

    else:
        # 單一檔案模式
        if os.path.isdir(args.output) or args.output.endswith(os.sep):
            if not os.path.exists(args.output):
                os.makedirs(args.output)
            filename = os.path.basename(args.input)
            out_path = os.path.join(args.output, filename)
        else:
            out_path = args.output

        process_file(args.input, out_path, args.label)
