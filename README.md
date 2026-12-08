# 橋梁裂縫分割(Bridge Crack Segmentation)

以 dacl10k 橋梁檢測影像訓練的裂縫語意分割模型。

最佳模型是 **DINOv3 ViT-L/16(解凍最後 6 層)+ Mask2Former**。在自行切分的 dacl10k test 集(1,582 張,訓練時未使用)上,容許 F1 為 **0.707**。

> 本 repo 只包含程式碼、實驗數據和 5 張範例圖。資料集、模型權重和自有橋梁照片都不在 repo 內,見[未包含的內容](#未包含的內容)。

## 成果摘要

| 項目 | 內容 |
|---|---|
| 模型 | DINOv3 ViT-L/16(timm `vit_large_patch16_dinov3.lvd1689m`)解凍最後 6 個 block,加上 Mask2Former head |
| 訓練資料 | dacl10k 70/10/20 切分的 train,5,537 張 |
| 推論方式 | 512 px 滑動視窗(步長 384)、左右翻轉 TTA、門檻 0.6(由 val 選出) |
| 測試資料 | test 1,582 張,其中 396 張有裂縫 |

| 指標(容許 5 px) | 數值 |
|---|---|
| **容許 F1** | **0.707**(95% CI 0.675–0.736) |
| 容許 Precision | 0.767 |
| 容許 Recall | 0.655 |
| 裂縫條數找回率 | 0.729(735 條找到 536 條) |
| 每張圖誤報區塊數 | 0.42 |

範例圖在 [runs/figs/uf6_test_samples/](runs/figs/uf6_test_samples/):5 張 test 圖的原圖、標註和預測,挑選方式見 `說明.csv` 和 [src/make_test_samples.py](src/make_test_samples.py)。

## 實驗結果

### 1. DINOv3 解凍層數(70/10/20 切分,test 1,582 張,門檻 0.6)

| 模型 | 容許 F1 | 容許 P | 容許 R | 條數找回率 | 誤報 / 張 |
|---|---|---|---|---|---|
| **解凍最後 6 層** | **0.707** | 0.767 | **0.655** | **0.729** | 0.42 |
| 完全凍結 | 0.689 | 0.777 | 0.619 | 0.698 | 0.35 |

- 配對 bootstrap 檢定:F1 +0.017(95% CI +0.004 ~ +0.031),差異顯著。
- 進步主要來自 Recall,代價是誤報略增,增加的誤報多在有裂縫的圖上。
- 原本規劃的解凍 12、24 層沒有執行。

腳本:[run_unfreeze.ps1](run_unfreeze.ps1)、[src/compare_uf0_uf6.py](src/compare_uf0_uf6.py)

### 2. 模型架構比較(80/10/10 切分,test 791 張)

| 模型 | 容許 F1(門檻 0.5) | 容許 F1(val 選的門檻) |
|---|---|---|
| **DINOv3(凍結)+ Mask2Former** | **0.690** | **0.694**(0.6) |
| SAM 3 微調 | 0.685 | 0.690(0.7) |
| DINOv3(凍結)+ 簡單 FPN head | 0.670 | 0.674(0.6) |

以 val 選的門檻做配對 bootstrap 檢定:

- **Mask2Former 對簡單 head:** F1 +0.020(CI +0.001 ~ +0.040),每張圖的誤報少 0.50 處。
- **Mask2Former 對 SAM 3:** F1 差異不顯著(CI −0.028 ~ +0.034)。Mask2Former 的 Precision 較高,SAM 3 的 Recall 較高。

因此選擇 DINOv3 + Mask2Former 繼續做實驗 1。

腳本:[src/dino_m2f.py](src/dino_m2f.py)、[src/sam3_ft.py](src/sam3_ft.py)、[src/eval_dacl_test.py](src/eval_dacl_test.py)、[src/compare_dacl_test.py](src/compare_dacl_test.py)

### 3. 測試時增強 TTA(凍結模型,70/10/20 切分,test 1,582 張)

| 方式 | 計算量 | 容許 F1 |
|---|---|---|
| 無 | 1× | 0.689 |
| 左右翻轉 | 2× | 0.689 |
| 8 種翻轉 / 旋轉(d4) | 8× | 0.693 |
| 多尺度(0.75 / 1 / 1.25) | 6.25× | 0.688 |
| d4 + 多尺度 | 12.25× | 0.694 |

d4 比左右翻轉只多 +0.004(CI −0.001 ~ +0.009,不顯著),卻慢 4 倍,所以部署時維持左右翻轉。

腳本:[src/eval_tta.py](src/eval_tta.py)

### 4. 早期實驗(自有 172 張照片)

在 dacl10k 成為主要資料集之前,我們先在自有照片(`bridge_crack_172`,未上傳)上做過以下實驗:

| 實驗 | 腳本 | 結果資料夾 |
|---|---|---|
| ConvNeXt-Tiny U-Net:只用自有資料、dacl10k 預訓練、預訓練後再微調 | [src/crackseg.py](src/crackseg.py)、[run_all.ps1](run_all.ps1) | `runs/own_only`、`runs/dacl`、`runs/dacl_ft` |
| SAM 3 微調,同樣三種設定 | [src/sam3_ft.py](src/sam3_ft.py)、[run_sam3.ps1](run_sam3.ps1) | `runs/sam3_own`、`runs/sam3_dacl`、`runs/sam3_dacl_ft` |
| SAM 3 zero-shot(文字提示) | [src/sam3_zeroshot.py](src/sam3_zeroshot.py) | `runs/sam3_zeroshot` |
| nnU-Net | [src/nnunet_prepare.py](src/nnunet_prepare.py)、[src/nnunet_run.py](src/nnunet_run.py) | `runs/nnunet_*.log` |
| DINOv3 + Mask2Former / 簡單 head(用全部 172 張評估) | [src/dino_m2f.py](src/dino_m2f.py)、[src/eval_all172.py](src/eval_all172.py) | `runs/dino_m2f`、`runs/dino_simple` |
| 機率平均 ensemble、背景遮罩後處理、誤報分析 | [src/ensemble_preds.py](src/ensemble_preds.py)、[src/fg_eval.py](src/fg_eval.py)、[src/fp_analysis.py](src/fp_analysis.py) | `runs/preds`、`runs/fg`、`runs/fp_analysis` |

這些實驗的容許範圍規則前後改過:早期用長邊的 0.5%,後來改成固定 5 px。數字請以各結果檔內的設定為準,不要直接和上面的 dacl10k 結果比較。

## 資料集:dacl10k

dacl10k 是 9,920 張德國真實橋梁檢測照片,共 19 個類別(13 種瑕疵、6 種構件),授權為 CC BY-NC 4.0。

本研究的使用方式:

- **只用官方 train + validation 的 7,910 張**,因為官方 test 沒有公開標註。
- **轉成二元分割:**
  - 裂縫(Crack)是前景;
  - 龜裂(ACrack)設為忽略區,不參與訓練和評估;
  - 其餘類別都當作背景。
- **前處理:** 影像長邊縮到 1,024 px 以內。
- **自行切分:** 依「有沒有裂縫」分層抽樣,seed 0。

| 切分 | train | val | test |
|---|---|---|---|
| 70/10/20(主要) | 5,537(含裂縫 1,387) | 791(198) | 1,582(396) |
| 80/10/10(實驗 2) | 6,328(1,585) | 791(198) | 791(198) |

val 只用來選最佳 epoch 和門檻,test 只用在最終評估。

## 評估指標

- **容許 Precision / Recall / F1:** 預測和標註各自放寬 5 px 後互相比對。所有 test 圖的像素先合併再計算(pooled)。
- **裂縫條數找回率:** 標註的每個連通區域算一條。若至少 20% 的像素落在預測範圍(放寬 5 px)內,就算找到。
- **每張圖誤報區塊數:** 預測中面積 ≥ 30 px、而且完全碰不到標註範圍(放寬 5 px)的連通區域數,除以圖數。
- **95% 信賴區間:** 以圖為單位重抽 10,000 次的 bootstrap。比較兩個模型時用配對 bootstrap。

實作在 [src/crackseg.py](src/crackseg.py) 的 `image_stats` 和 `summarize`。

## 環境

- **硬體:** Windows 11、NVIDIA RTX 5090(32 GB)。訓練時 VRAM 用量約 21 GB。
- **軟體:** Python 3.11、PyTorch 2.11(CUDA 12.8),其他套件見 [requirements.txt](requirements.txt)。
- **預訓練權重:** DINOv3 和 SAM 3 從 Hugging Face 下載。如果下載時出現 401 或 403,要先到該模型的 Hugging Face 頁面同意授權,再用 `hf auth login` 登入。

## 重現步驟

```powershell
# 1. 下載 dacl10k(FiftyOne 格式)
hf download Voxel51/dacl10k --repo-type dataset --local-dir public_data/dacl10k
# 2. 轉成裂縫二元遮罩(長邊 ≤ 1024 px)
python -I src/prepare_dacl.py public_data/dacl10k public_data/dacl10k_crack
# 3. 切分 70/10/20
python src/make_dacl_split.py 70 10 20
# 4. 訓練(解凍最後 6 層;RTX 5090 約 7 小時)
python src/dino_m2f.py --vram_gb 24 train --head m2f --data dacl712 --out runs/dino_m2f_dacl712_uf6 --unfreeze 6 --bb_lr 1e-5
# 5. 在 test 上評估
python src/eval_dacl_test.py dino runs/dino_m2f_dacl712_uf6/best.pt
# 6. 匯出部署用權重,輸出 deploy/crack_uf6.pt
python src/export_deploy.py
# 7. 推論
python deploy/crack_infer.py photo.jpg --out out/
```

## 推論 / 部署

[deploy/](deploy/) 裡的 [crack_infer.py](deploy/crack_infer.py) 是獨立的推論程式,不需要訓練程式碼,也不需要連 Hugging Face。

- **Python 用法:** `CrackSegmenter().predict(rgb)` 會回傳機率圖、遮罩和裂縫區域列表。
- **命令列用法:** `python deploy/crack_infer.py 圖片... --out 資料夾`。
- **安裝與自我測試:** 見 [deploy/README.md](deploy/README.md)。

權重檔 `deploy/crack_uf6.pt`(1.25 GB)不在 repo 內,可用步驟 6 重新產生。

## 專案結構

```
src/                 訓練、評估、作圖程式
deploy/              獨立推論程式與部署說明
runs/                實驗紀錄與評估結果(只含 JSON / log / CSV 和 5 張範例圖)
docs/                早期 baseline 摘要
run_*.ps1            批次執行實驗的腳本
make_split.py        自有 172 張照片的切分
requirements.txt     訓練環境套件
```

主要程式:

| 檔案 | 用途 |
|---|---|
| [src/crackseg.py](src/crackseg.py) | 共用模組:資料讀取、滑動視窗推論、評估指標;也包含 ConvNeXt U-Net 的訓練 |
| [src/dino_m2f.py](src/dino_m2f.py) | DINOv3 + Mask2Former / 簡單 head 的訓練(`--unfreeze` 設定解凍層數) |
| [src/sam3_ft.py](src/sam3_ft.py) | SAM 3 微調 |
| [src/prepare_dacl.py](src/prepare_dacl.py) | dacl10k 轉成裂縫二元遮罩 |
| [src/make_dacl_split.py](src/make_dacl_split.py) | dacl10k 分層切分 |
| [src/eval_dacl_test.py](src/eval_dacl_test.py) | 在 dacl10k test 上評估,含 bootstrap 信賴區間 |
| [src/eval_tta.py](src/eval_tta.py) | TTA 比較 |
| [src/compare_dacl_test.py](src/compare_dacl_test.py)、[src/compare_uf0_uf6.py](src/compare_uf0_uf6.py) | 模型間的配對 bootstrap 比較 |
| [src/export_deploy.py](src/export_deploy.py) | 匯出部署用權重和自我測試資料 |
| [src/make_test_samples.py](src/make_test_samples.py) | 產生 5 張範例圖 |
| [src/dacl_stats.py](src/dacl_stats.py) | dacl10k 的類別與尺寸統計 |

## 未包含的內容

| 內容 | 原因 | 本機位置 |
|---|---|---|
| dacl10k 原始資料和轉換後資料 | 體積大,可依重現步驟重新下載 | `public_data/` |
| 自有 172 張橋梁照片和它們的結果圖 | 非公開資料 | `bridge_crack_172/`、`runs/figs/`、`review/` |
| 模型權重(`*.pt`) | 檔案太大(部署權重 1.25 GB) | `runs/*/best.pt`、`deploy/crack_uf6.pt` |
| 預測機率圖和大量結果圖 | 體積大 | `runs/preds/`、`runs/figs/` |
| nnU-Net 資料 | 體積大 | `nnunet/` |

## 授權注意事項

- **dacl10k 是 CC BY-NC 4.0,只能用於非商業用途。** 用它訓練出的模型如果要商用,需要先向作者取得授權,或改用自有資料重新訓練。
- **DINOv3、SAM 3 的預訓練權重各有 Meta 的授權條款,** 使用前請自行確認。

## 引用

```bibtex
@InProceedings{Flotzinger_2024_WACV,
  author    = {Flotzinger, Johannes and R\"osch, Philipp J. and Braml, Thomas},
  title     = {dacl10k: Benchmark for Semantic Bridge Damage Segmentation},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2024},
  pages     = {8626--8635}
}
```
