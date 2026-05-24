# 🖐️ 剪刀石頭布手勢辨識與即時影像分類系統

本專案實作了基於傳統機器學習（**SVM / HOG+SVM**）與深度學習（**MobileNetV2**）的「剪刀、石頭、布」手勢辨識系統。本系統支援在一般電腦及嵌入式邊緣設備（如 Raspberry Pi 4）上流暢運作，並具備即時相機影像分類、雙重幾何驗證閘門以及非同步多執行緒優化。

---

## 📂 專案資料夾結構

本專案經過完整重構與模組化整理，整體檔案目錄結構如下：

```text
HW4整理版/
├── dataset/                     # 手勢影像資料集
│   ├── train/                   # 訓練集影像 (rock, paper, scissors)
│   ├── test/                    # 測試集影像 (rock, paper, scissors)
│   └── validation/              # 驗證集影像 (rock, paper, scissors)
│
├── train/                       # 模型訓練腳本與環境依賴
│   ├── requirements.txt         # 訓練端套件依賴清單
│   ├── train_svm.py             # 方案 A-1：基礎灰階扁平化像素 SVM 訓練
│   ├── train_hog_svm.py         # 方案 A-2：進階 HOG 特徵提取 + 線性 SVM 訓練
│   └── train_mobilenet.py       # 方案 B：MobileNetV2 遷移學習卷積神經網路訓練
│
├── demo/                        # 測試、推理與相機即時展示程式
│   ├── requirements.txt         # 展示端套件依賴清單
│   ├── rps_svm_model.pkl        # 方案 A-1 訓練好的基礎 SVM 模型檔
│   ├── rps_hog_svm_model.pkl    # 方案 A-2 訓練好的 HOG+SVM 模型檔
│   ├── rps_mobilenet_v2.h5      # 方案 B 訓練好的 MobileNetV2 權重檔
│   ├── test_svm.py              # 方案 A-1 測試集評估程式 (輸出指標報告)
│   ├── test_hog_svm.py          # 方案 A-2 測試集評估程式 (輸出指標報告)
│   ├── test_mobilenet.py        # 方案 B 測試集評估程式 (輸出指標報告)
│   ├── camera.py                # webcam 基本影像串流測試程式
│   ├── camera_svm.py            # 方案 A-1：即時相機辨識 (基本 SVM)
│   ├── camera_hog_svm.py        # 方案 A-2：即時相機辨識 (HOG+SVM + 膚色遮罩指縫雙重驗證)
│   └── camera_mobileNet.py      # 方案 B：即時相機辨識 (MobileNetV2 + 非同步推理多執行緒)
│
├── hog_svm的聊天紀錄.txt         # 傳統 ML 方案（HOG+SVM、二值化、膚色過濾、指縫雙重校驗）AI 協作對話
├── mobilenet的聊天紀錄.md        # 深度學習方案（MobileNetV2 選型、樹莓派部署優化）AI 協作對話
├── demo影片.mp4                 # 即時相機辨識之實機展示錄影影片 (符合10次辨識與 Error 檢出要求)
├── 報告.md                       # 專案實驗專題報告 (Markdown 格式)
├── 報告.html                     # 專案實驗專題報告 (豪華炫酷網頁版，可直接瀏覽器開啟)
├── 測試_hog_svm.jpg             # HOG+SVM 模型在測試集上的分類報告截圖
├── 測試_mobilenet.jpg           # MobileNetV2 模型在測試集上的分類報告截圖
├── 使用test程式的截圖.jpg        # test 程式於終端機運作時的成果截圖
├── 使用camera程式的截圖.jpg      # camera 即時影像辨識程式執行時的成果截圖
└── test.jpg                     # 模型測試評估曲線/數據圖
```

---

## 🛠️ 核心檔案與辨識方案說明

專案中提供三種辨識成熟度不同的開發方案，使用者可依據硬體資源進行選擇：

### 1. 方案 A-1：基礎灰階像素 SVM 方案 (`train_svm.py` & `camera_svm.py`)
- **特徵提取**：無特徵工程。直接將灰階化圖像縮放為 $64 \times 64$ 並拉平（Flatten）為 $4096$ 維向量。
- **分類器**：採用 RBF 核支持向量機 (`SVC(kernel='rbf')`)。
- **優缺點**：極易受光照、背景和位移干擾，泛化能力偏弱。

### 2. 方案 A-2：HOG+SVM 邊緣梯度與雙重驗證方案 (`train_hog_svm.py` & `camera_hog_svm.py`)
- **特徵提取**：使用 **HOG (Histogram of Oriented Gradients)**，精確捕捉手部邊緣輪廓梯度。
- **即時相機工程優化**（**本專案極力推薦之超流暢方案**）：
  1. **YCrCb 膚色過濾**：排除非人類膚色背景雜訊干擾。
  2. **白色面積檢查**：防範空畫面無手時，背景隨機被誤判為石頭（No Hand Detected）。
  3. **幾何指縫計數雙重驗證**：利用 `convexityDefects` 計算指縫凹凸點（Rock=0，Scissors=1，Paper $\ge 3$），唯有 SVM 分類與指縫數對齊才顯示成功，其餘異常狀態自動觸發 **Error** 警報。

### 3. 方案 B：MobileNetV2 遷移學習方案 (`train_mobilenet.py` & `camera_mobileNet.py`)
- **模型架構**：使用在 ImageNet 上預訓練的輕量化卷積神經網路骨幹 **MobileNetV2**，藉由深度可分離卷積（Depthwise Separable Convolutions）極大壓縮計算量。
- **相機端優化**：由於 TensorFlow 深度學習模型推理較為耗時，`camera_mobileNet.py` 內建 **`fixed_box_inference_worker` 非同步執行緒**，將影像擷取與 AI 推理線程分離，防止視訊串流卡頓，維持畫面超高流暢度 (FPS)。

---

## 🚀 快速上手與執行指南

### 1. 安裝環境依賴套件
在執行前，請在終端機中安裝所需的 Python 套件庫：
```bash
pip install scikit-learn opencv-python numpy joblib scikit-image tensorflow
```
*(若不需要執行 MobileNetV2 方案，可不裝 `tensorflow`，即可流暢執行 HOG+SVM 方案)*

### 2. 執行模型測試與評估
您可以載入已訓練好的權重，對 `dataset/test` 進行預測並輸出指標（Accuracy, Precision, Recall, F1-Score）：

**評估 HOG+SVM 模型**：
```bash
cd demo
python test_hog_svm.py
```

**評估 MobileNetV2 模型**（需安裝 TensorFlow）：
```bash
cd demo
python test_mobilenet.py
```

### 3. 執行即時影像相機辨識 (Webcam)
請確保您的電腦已連線視訊鏡頭 (Webcam)，切換至 `demo` 資料夾並啟動對應相機程式：

**執行 HOG+SVM 雙重防護辨識**：
```bash
cd demo
python camera_hog_svm.py
```
- 將手掌置於畫面中央的**青色 ROI 辨識框**內。
- 畫面左上方會即時輸出 `Result: Rock / Paper / Scissors` 或 `Error` / `No Hand Detected`。
- 按下 **`q`** 鍵可安全關閉相機退出。

**執行 MobileNetV2 線程優化辨識**：
```bash
cd demo
python camera_mobileNet.py
```
- 將手掌置於畫面中央的**綠色 Scan Area 框**內。
- 按下 **`q`** 鍵可安全關閉相機退出。

---

## 📈 報告與指標檢視

我們為本專題撰寫了非常詳盡、排版極致美觀的實驗報告。您可以透過以下兩種方式檢視：
1. **Markdown 簡潔版**：直接點擊開啟根目錄下的 **[報告.md](file:///c:/Users/黃喻琦/Downloads/HW4整理版/報告.md)**。
2. **豪華網頁版**：直接雙擊或用瀏覽器開啟 **[報告.html](file:///c:/Users/黃喻琦/Downloads/HW4整理版/報告.html)**。該網頁版本採用現代暗色主題、毛玻璃特效（Glassmorphism）、響應式佈局以及豐富的指標數據對比表格，能讓您的專題呈現效果拉滿！
