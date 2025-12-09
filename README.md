# Cardiac Segmentation Project

本專案基於 nnU-Net v2 框架，針對心臟分割（背景、心肌、瓣膜、鈣化）與極端類別不平衡問題，設計了客製化的 Trainer、Ensemble 策略與後處理流程。


## 1. 執行環境與安裝

本研究於 Linux 環境下進行。請確保已安裝 Python 3.10+ 與 CUDA 環境。

### 安裝步驟

1.  建置 Python 環境 (建議使用 conda 或 virtualenv)。
2.  進入 `nnUNet` 資料夾，使用 `pyproject.toml` 進行安裝：

    ```bash
    cd nnUNet
    pip install -e .
    ```

    此指令會自動安裝所有相依套件 (包含 PyTorch, batchgenerators, simpleitk, nibabel 等)。

## 2. 資料前處理

### 資料結構

原始 NIfTI 影像需依照 nnU-Net 格式整理：
- `nnUNet_raw/DatasetXXX_Cardiac/imagesTr/`: 訓練影像 (patient0001_0000.nii.gz ~ patient0050_0000.nii.gz)
- `nnUNet_raw/DatasetXXX_Cardiac/labelsTr/`: 訓練標註 (patient0001.nii.gz ~ patient0050.nii.gz)
- `nnUNet_raw/DatasetXXX_Cardiac/imagesTs/`: 測試影像 (patient0051_0000.nii.gz ~ patient0051_0000.nii.gz)
- `nnUNet_raw/DatasetXXX_Cardiac/dataset.json`: 資料集定義檔

### dataset.json 範例

```json
{
	"channel_names": {
		"0": "CT"
	},
	"labels": {
		"background": 0,
		"a": 1,
		"b": 2,
		"c": 3
	},
	"numTraining": 50,
	"file_ending": ".nii.gz"
}
```
*(請依實際資料集名稱與數量修改 `dataset.json`)*

### 前處理指令

設定好 `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` 環境變數後，執行標準前處理：

```bash
nnUNetv2_plan_and_preprocess -d XXX -c 3d_fullres 3d_lowres --verify_dataset_integrity
```

## 3. 訓練策略與指令

本專案包含以下訓練變體：

### Class Weighted Trainer
使用自訂類別權重，解決類別不平衡。
```bash
nnUNetv2_train DatasetXXX 3d_fullres 0 -tr nnUNetTrainerClassWeighted
```

### Edge Focused Tversky Trainer
針對細小結構與邊界強化 (Tversky Loss + Edge Weight Warmup)。
```bash
nnUNetv2_train DatasetXXX 3d_fullres 0 -tr nnUNetTrainerEdgeFocusedTversky
```

### 標準與 Cascade 模型
```bash
nnUNetv2_train DatasetXXX 3d_fullres 0  # Standard FullRes
nnUNetv2_train DatasetXXX 3d_lowres 0   # LowRes for Cascade
nnUNetv2_train DatasetXXX 3d_cascade_fullres 0 # Cascade FullRes
```
*(請依序完成所有 Fold 的訓練)*

## 4. 模型預測 (Inference)

在進行 Ensemble 前，需先針對測試集產生預測結果與機率圖 (.npz)。
請針對每個模型執行以下指令 (務必加上 `--save_probabilities`)：

### 各模型預測範例

#### 1. Standard FullRes
```bash
nnUNetv2_predict -d DatasetXXX -i nnUNet_raw/DatasetXXX/imagesTs -o output/fullres_all -f 0 1 2 3 4 all -tr nnUNetTrainer -c 3d_fullres -p nnUNetPlans --save_probabilities
```

#### 2. Class Weighted Trainer
```bash
nnUNetv2_predict -d DatasetXXX -i nnUNet_raw/DatasetXXX/imagesTs -o output/classweighted_all -f 0 1 2 3 4 all -tr nnUNetTrainerClassWeighted -c 3d_fullres -p nnUNetPlans --save_probabilities
```

#### 3. Edge Focused Tversky Trainer
```bash
nnUNetv2_predict -d DatasetXXX -i nnUNet_raw/DatasetXXX/imagesTs -o output/edgetversky_all -f 0 1 2 3 4 all -tr nnUNetTrainerEdgeFocusedTversky -c 3d_fullres -p nnUNetPlans --save_probabilities
```

#### 4. Cascade FullRes
(需先完成 LowRes 預測，此處僅列出 Cascade FullRes 部分)
```bash
nnUNetv2_predict -d DatasetXXX -i nnUNet_raw/DatasetXXX/imagesTs -o output/cascade_all -f 0 1 2 3 4 all -tr nnUNetTrainer -c 3d_cascade_fullres -p nnUNetPlans --save_probabilities
```

## 5. 推論與 Ensemble 完整流程

### 步驟一：搜尋最佳 Ensemble 權重

使用 `ensemble/weight_NelderMead.py` 在 Validation 集上搜尋最佳權重。

**使用方式**：
1. 開啟 `ensemble/weight_NelderMead.py`。
2. **修改變數**：
    - `MODEL_FOLDERS`: 填入包含 Validation 預測結果 (.npz) 的模型資料夾列表。
    - `GT_FOLDER`: 填入 Ground Truth 資料夾路徑。
    - `OUTPUT_JSON`: 輸出結果檔名。
3. **執行**：
    ```bash
    python ensemble/weight_NelderMead.py
    ```

### 步驟二：執行加權 Ensemble 並輸出

使用 `ensemble/myensemble.py` 在測試集上產生最終 Segmentation。

**使用方式**：
1. 開啟 `ensemble/myensemble.py`。
2. **修改最下方的參數**：
    - `model_folders`: 填入測試集的模型預測資料夾 (需含 .npz)。
    - `ensemble_weights`: 填入步驟一搜尋到的最佳權重矩陣。
    - `output_folder`: 指定輸出 NIfTI 的資料夾。
3. **執行**：
    ```bash
    python ensemble/myensemble.py
    ```

### 步驟三：幾何後處理 (Post-processing)

使用 `postprocess.py` 對特定類別（如心肌 Label 1）提取最大連通凸包，去除雜訊。

**使用方式** (CLI 指令)：

```bash
python ensemble/postprocess.py \
  -i /path/to/ensemble_output \
  -o /path/to/final_postprocessed_output \
  -l 1 \
  -m 2.5d
```

- `-i`: 輸入資料夾 (Ensemble 後的 NIfTI)。
- `-o`: 輸出資料夾 (最終結果)。
- `-l`: 目標 Label (預設 1)。
- `-m`: 方法，`2.5d` (快速, Slice-by-slice) 或 `3d` (完整 3D 凸包)。

## 6. 專案結構

```
.
├── data_process/             # 資料處理工具
├── ensemble/
│   ├── weight_NelderMead.py  # [需編輯] 權重搜尋
│   ├── myensemble.py         # [需編輯] 執行 Ensemble
│   └── postprocess.py        # [CLI] 後處理工具
├── nnUNet/
│   ├── pyproject.toml        # 安裝設定檔
│   └── nnunetv2/
│       └── training/
│           └── nnUNetTrainer/
│               ├── nnUNetTrainerClassWeighted.py
│               └── nnUNetTrainerEdgeFocusedTversky.py
├── statistics/
│   └── label_statistics.json
└── README.md
```
