import numpy as np
import os
import json
import nibabel as nib
from scipy.optimize import minimize
from pathlib import Path
from multiprocessing import Pool, cpu_count

# ================= 配置區域 (請依實際情況修改) =================

# 模型預測結果資料夾列表 (請填入您的 4 個模型路徑)
MODEL_FOLDERS = [
    "/nfs/home/dylan0126/project1/compare_difference/cascade_validation",
    "/nfs/home/dylan0126/project1/compare_difference/ClassWeight_validation",
    "/nfs/home/dylan0126/project1/compare_difference/EdgeTversky_validation",
    "/nfs/home/dylan0126/project1/compare_difference/fullres_validation"
]

# Ground Truth 資料夾 (通常在 nnUNet_raw/DatasetXXX/labelsTr)
GT_FOLDER = "/nfs/home/dylan0126/project1/nnUNet_raw/Dataset001_MyDataset/labelsTr"

# 輸出的 JSON 檔案路徑
OUTPUT_JSON = "oracle_ensemble_results.json"

# 目標類別 (例如 [1, 2, 3])。若為 None 則計算所有非 0 類別。
TARGET_CLASSES = [1, 2, 3]

# ============================================================

def softmax(x):
    """將原始分數轉換為總和為 1 的機率分佈 (數值穩定版)"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def compute_metrics_fast(pred, gt, classes):
    """
    計算 Dice 和 IoU
    回傳: (avg_dice, avg_iou)
    """
    dice_scores = []
    iou_scores = []
    
    for c in classes:
        p = (pred == c)
        g = (gt == c)
        
        intersection = np.sum(p & g) # 使用 bitwise AND 加速 boolean array
        sum_p = np.sum(p)
        sum_g = np.sum(g)
        union = sum_p + sum_g - intersection
        
        # Dice
        if sum_p + sum_g == 0:
            dice_scores.append(1.0)
        else:
            dice_scores.append(2.0 * intersection / (sum_p + sum_g))
            
        # IoU
        if union == 0:
            iou_scores.append(1.0)
        else:
            iou_scores.append(intersection / union)
            
    return np.mean(dice_scores), np.mean(iou_scores)

def load_case_data(case_id):
    """讀取單一 Case 的所有模型預測與 GT"""
    try:
        # 1. 讀取 GT
        # 嘗試不同的副檔名
        gt_path = Path(GT_FOLDER) / f"{case_id}.nii.gz"
        if not gt_path.exists():
            gt_path = Path(GT_FOLDER) / f"{case_id}.nii"
        
        if not gt_path.exists():
            return None, f"GT not found for {case_id}"
            
        gt_nii = nib.load(str(gt_path))
        gt_data = gt_nii.get_fdata().astype(np.uint8)
        
        # 2. 讀取模型預測
        model_probs = []
        for folder in MODEL_FOLDERS:
            npz_path = Path(folder) / f"{case_id}.npz"
            if not npz_path.exists():
                return None, f"Missing .npz in {folder}"
            
            d = np.load(npz_path)
            # 支援不同的 key 名稱
            if 'probabilities' in d:
                p = d['probabilities']
            elif 'softmax' in d:
                p = d['softmax']
            else:
                p = d[list(d.keys())[0]]
            
            # 檢查並修正維度 (C, Z, Y, X) -> (C, X, Y, Z)
            # 假設 GT 是 (X, Y, Z)
            if p.ndim == 4 and gt_data.ndim == 3:
                # 如果 p 的後三維與 GT 形狀不符，嘗試轉置
                if p.shape[1:] != gt_data.shape:
                    # 常見情況：nnUNet (C, Z, Y, X) vs Nibabel (X, Y, Z)
                    # 需要轉成 (C, X, Y, Z) -> transpose(0, 3, 2, 1)
                    if p.shape[1] == gt_data.shape[2] and p.shape[3] == gt_data.shape[0]:
                        p = p.transpose(0, 3, 2, 1)
                    else:
                        # 簡單防呆：若形狀完全對不上，可能需要更複雜的處理
                        pass 

            model_probs.append(p.astype(np.float32))
            
        return (gt_data, model_probs), None
        
    except Exception as e:
        return None, str(e)

def optimize_single_case(args):
    """
    對單一 Case 執行 Nelder-Mead 優化
    """
    case_id, data = args
    gt_data, model_probs = data
    
    # 確定目標類別
    classes = TARGET_CLASSES
    if classes is None:
        classes = np.unique(gt_data)
        classes = classes[classes != 0] # 排除背景
    
    # 用於記錄搜尋過程中的所有評估結果
    # 格式: {'score': float, 'weights': list, 'dice': float, 'iou': float}
    history = []
    
    def objective(raw_weights):
        weights = softmax(raw_weights)
        
        # Ensemble
        ensemble_prob = np.zeros_like(model_probs[0])
        for i, w in enumerate(weights):
            ensemble_prob += w * model_probs[i]
            
        pred_seg = np.argmax(ensemble_prob, axis=0).astype(np.uint8)
        
        dice, iou = compute_metrics_fast(pred_seg, gt_data, classes)
        score = 0.5 * (dice + iou)
        
        # 記錄結果 (保留小數點後 4 位以避免過多重複)
        record = {
            'score': float(score),
            'weights': [float(w) for w in weights],
            'dice': float(dice),
            'iou': float(iou)
        }
        history.append(record)
        
        return -score # Minimize negative score
    
    # 初始權重 (均勻)
    n_models = len(model_probs)
    x0 = np.ones(n_models)
    
    # 執行優化
    # 使用較寬鬆的容忍度以加快速度，因為我們主要想要搜尋路徑上的點
    res = minimize(objective, x0, method='Nelder-Mead', options={'maxiter': 50, 'xatol': 1e-3})
    
    # 整理結果：找出前三高分
    # 1. 根據 score 排序 (由大到小)
    sorted_history = sorted(history, key=lambda x: x['score'], reverse=True)
    
    # 2. 去除重複的權重組合 (簡單用 score 和 第一個權重做 key)
    unique_results = []
    seen = set()
    for item in sorted_history:
        # 建立一個特徵 key 來判斷是否重複 (取小數點後 3 位)
        key = (round(item['score'], 5), round(item['weights'][0], 3))
        if key not in seen:
            unique_results.append(item)
            seen.add(key)
        if len(unique_results) >= 3:
            break
            
    return case_id, unique_results

def main():
    # 1. 掃描檔案
    print(f"Scanning for cases in {MODEL_FOLDERS[0]}...")
    files = list(Path(MODEL_FOLDERS[0]).glob("*.npz"))
    case_ids = [f.stem for f in files]
    print(f"Found {len(case_ids)} cases.")
    
    # 2. 準備資料 (為了節省記憶體，我們採用「讀取一個 -> 處理一個」的策略，或者分批處理)
    # 由於 Python Multiprocessing 傳遞大量資料很慢，我們在 Worker 內部讀檔會比較好，
    # 但為了避免重複讀檔 IO，我們這裡示範「主程序讀檔 -> 傳給 Worker」
    # 注意：如果資料量過大，建議改為在 optimize_single_case 內部讀檔
    
    # 這裡改為：傳遞 case_id 給 worker，worker 自己讀檔 (避免 IPC 瓶頸)
    # 但為了共用 load_case_data 邏輯，我們需要微調
    
    results_dict = {}
    
    # 使用 Pool 進行並行運算
    # 注意：每個 Worker 會佔用不少 RAM (因為要載入多個模型的 Prob map)
    # 請根據 RAM 大小調整 processes 數量
    n_workers = min(48, cpu_count() // 2) 
    print(f"Starting optimization with {n_workers} workers...")
    
    with Pool(processes=n_workers) as pool:
        # 建立任務列表
        tasks = []
        
        # 為了避免一次讀入所有資料爆 RAM，我們採用 Generator 或分批
        # 這裡簡單起見，我們讓 Worker 自己讀檔
        # 我們需要把 load_case_data 的邏輯搬到 worker 能夠存取的地方
        
        # 重新包裝任務：只傳 case_id
        # Worker 函數需要修改為包含讀檔
        
        async_results = []
        for cid in case_ids:
            async_results.append(pool.apply_async(worker_wrapper, (cid,)))
            
        # 收集結果
        for i, res in enumerate(async_results):
            cid, top3 = res.get()
            if top3 is not None:
                results_dict[cid] = top3
                print(f"[{i+1}/{len(case_ids)}] Finished {cid}. Best Score: {top3[0]['score']:.4f}")
            else:
                print(f"[{i+1}/{len(case_ids)}] Failed {cid} (Check logs)")

    # 3. 輸出 JSON
    print(f"Saving results to {OUTPUT_JSON}...")
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(results_dict, f, indent=4)
    print("Done.")

def worker_wrapper(case_id):
    """
    Worker 函數：負責讀檔和優化
    """
    data, error = load_case_data(case_id)
    if data is None:
        print(f"Error loading {case_id}: {error}")
        return case_id, None
        
    return optimize_single_case((case_id, data))

if __name__ == "__main__":
    main()
