# 橋梁裂縫偵測:推論套件

這個套件會在照片中找出裂縫。它輸出三樣東西:疊圖、裂縫遮罩,以及每個裂縫區域的位置。

模型由兩部分組成:
- DINOv3 ViT-L,最後 6 層經過微調;
- Mask2Former。

模型用 dacl10k 訓練。在 1,582 張 test 圖上,容許 F1 為 0.707(容許誤差 5 px,門檻 0.6)。

整個套件可以獨立執行。它不需要訓練用的程式碼,不需要連網,也不需要 Hugging Face 帳號。

## 檔案

| 檔案 | 內容 |
|---|---|
| `crack_infer.py` | 推論程式:可以從命令列執行,也可以在 Python 中 `import` |
| `crack_uf6.pt` | 模型權重,1.25 GB |
| `requirements.txt` | 套件版本,與訓練機相同 |
| `selftest/` | 4 張 dacl10k test 圖片,以及訓練機算出的參考結果 |

## 需求

- NVIDIA 顯卡,空閒記憶體至少 4 GB。實測峰值為 3.0 GB,RTX 2080 的 8 GB 就夠用。
- NVIDIA 驅動 **520 以上**。這台伺服器目前是 440.100,必須升級。
  - 新驅動仍然可以執行舊的 CUDA 程式,所以升級不會讓機器上原有的 CUDA 10.2 程式失效。
- Python 3.11。伺服器上現有的 Python 3.10.0 不要動,另外裝一個就好,做法見下面第 4 步。

### 為什麼用 PyTorch 2.5.1

- 伺服器是 Ubuntu 18.04,系統函式庫 glibc 的版本是 2.27。
- PyTorch 2.6 以後的 Linux 版本需要 glibc 2.28,在這台裝不上去,所以改用 2.5.1。
- 已在訓練機上確認:2.5.1 和訓練用的 2.11 算出的結果相同。機率最大差 0.000003,遮罩沒有任何像素不同。

## 安裝(Ubuntu 18.04)

**1. 升級 NVIDIA 驅動**(需要 sudo,裝完要重開機,網站會中斷幾分鐘)

這台伺服器的 440 驅動是和 CUDA 10.2 一起,從 NVIDIA 的 CUDA 套件來源安裝的,並由 `cuda-drivers 440` 綁住。所以直接執行 `apt install nvidia-driver-530` 會失敗,出現「held broken packages」。

做法是在同一個指令裡,安裝 Ubuntu 官方的 530.41.03,同時移除 440 和 `cuda-drivers`:
- CUDA 10.2 / 11.0 的函式庫會保留;
- 只會移除 `cuda`、`cuda-10-2`、`cuda-runtime-10-2`、`cuda-demo-suite-10-2` 這幾個總括套件。

這個做法已在 2026-12-08 模擬確認過。

```bash
dpkg -l | grep "linux-headers-$(uname -r)"   # 確認已安裝核心標頭檔(編譯驅動模組需要)
sudo apt-mark manual $(dpkg -l 'cuda-*' | awk '/^ii/{print $2}')   # 保護 CUDA 函式庫,之後 apt autoremove 不會刪掉
sudo apt-get install -t bionic-updates nvidia-driver-530 cuda-drivers- nvidia-driver-440- nvidia-dkms-440- nvidia-kernel-common-440- nvidia-kernel-source-440- nvidia-utils-440- nvidia-compute-utils-440- xserver-xorg-video-nvidia-440- libnvidia-cfg1-440- libnvidia-common-440- libnvidia-common-450- libnvidia-compute-440- libnvidia-decode-440- libnvidia-encode-440- libnvidia-extra-440- libnvidia-fbc1-440- libnvidia-gl-440- libnvidia-ifr1-440-
sudo reboot
nvidia-smi                                   # 確認 Driver Version 為 530.41.03
```

重開機後如果 `nvidia-smi` 失敗,請檢查 `dkms status` 和 `dmesg | grep -i nvidia | tail -20` 的輸出。

**2. 依驅動版本選 PyTorch 的 CUDA 版本**

| `nvidia-smi` 顯示的 Driver Version | 第 4 步指令裡的 `<CU>` |
|---|---|
| 550 以上 | `cu124` |
| 530–549 | `cu121`(這台伺服器裝 530 後用這個) |
| 520–529 | `cu118` |

**3. 把整個 `deploy/` 資料夾複製到伺服器**,例如:

```bash
rsync -av deploy/ user@server:~/crack/
```

**4. 建立 Python 環境。**

用 uv 另外裝一個 Python 3.11。這個 Python 只放在這個資料夾的環境裡,不影響系統。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # 安裝 uv(只需一次;裝完重新開一個終端機)
cd ~/crack
uv venv -p 3.11 --seed .venv && source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/<CU> --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
```

指令中的 `<CU>` 換成第 2 步表格裡對應的值。

如果伺服器不能連網,要另外準備離線安裝包。

**5. 自我檢查。**

```bash
python crack_infer.py --selftest
```

最後一行應該是 `SELF-TEST PASSED`。這行代表這台機器算出的結果和訓練機一致。程式也會印出每張圖的秒數和顯卡記憶體用量。

在 RTX 2080 上,程式會自動改用 fp16,因為 2080 不支援 bf16。fp16 和 bf16 的結果相同:30 張 test 圖的 F1 為 0.8080 對 0.8083。

## 使用

### 命令列

```bash
python crack_infer.py photo1.jpg photo2.jpg --out results/
python crack_infer.py photo.jpg --out results/ --no_tta     # 不做左右翻轉,快約一倍,準確度略低
```

每張照片會輸出四個檔案:

| 檔案 | 內容 |
|---|---|
| `<名稱>_overlay.jpg` | 原照片,裂縫塗成藍色。為了讓細裂縫在縮小顯示時看得到,線條加粗了 2 px。藍色對色弱者也容易和灰色混凝土區分。 |
| `<名稱>_mask.png` | 裂縫遮罩:255 為裂縫,0 為非裂縫。 |
| `<名稱>_prob.png` | 裂縫機率 × 255。 |
| `<名稱>.json` | 裂縫像素數與面積比例、每個裂縫區域的外框(x, y, w, h)和像素數,以及處理秒數。只列出 30 px 以上的區域。 |

### 在網站程式中呼叫(Python)

```python
from crack_infer import CrackSegmenter, read_rgb
seg = CrackSegmenter('crack_uf6.pt')        # 伺服器啟動時載入一次,約 10–20 秒,之後每個請求共用
rgb = read_rgb(uploaded_bytes)              # 會依 EXIF 把手機照片轉正
r = seg.predict(rgb)                        # dict: mask, prob, regions, crack_pixels, crack_fraction, seconds ...
overlay = seg.overlay(rgb, r['mask'])       # RGB uint8 陣列
```

`predict` 內部有鎖,多個請求同時進來時會排隊,一次只有一張照片使用顯卡。

## 處理方式

處理流程和訓練時的評估完全相同。在訓練機上,這個套件的輸出和訓練程式逐像素一致。

1. 長邊超過 2048 px 的照片,先縮到 2048 px。自家橋梁照片評估時也是這樣處理。結果最後會放大回原尺寸。
2. 照片切成 512 px 的視窗(步距 384),每個視窗放大 2 倍後送進模型。
3. 預設每個視窗再左右翻轉算一次,兩次取平均。
4. 機率 ≥ 0.6 判定為裂縫。

## 速度

| 機器 | 1024×768 照片 | 4032×3024 手機照片 |
|---|---|---|
| RTX 5090(訓練機) | 約 1 秒 | 約 3.5 秒 |
| RTX 2080 | 估計 4–6 秒,以自我檢查實測為準 | 估計 15–20 秒 |
| 只用 CPU(8 執行緒,不翻轉) | 900×675 照片約 40 秒 | 2–3 分鐘以上 |

手機照片會先縮到 2048 px 才處理,所以耗時取決於縮小後的尺寸。

## 注意

- **授權**:DINOv3 權重適用 Meta 的 DINOv3 授權條款。用於商業或對外服務前,請先確認條款允許這種用法。
- **適用範圍**:模型只用 dacl10k 訓練。在 dacl10k 中被標為龜裂(alligator crack)的區域,訓練和評估時都不計分。
- **誤報**:沒有裂縫的照片中,約 19% 至少會有一處誤報。結果請由人員複核。
