# 🍽️ 200 道菜辨識 + 營養(影像辨識組 新版：Food-101 + 台灣菜)

一張餐點照片 → 辨識是 **200 道菜**中的哪一道(Food-101 101 道 + Taiwanese Food-101 台灣菜，合併重複後 200 類；Keras + EfficientNetB0，測試集 top-1 73.0%)
→ 查出一份的熱量、蛋白質、脂肪、碳水(Food-101:**USDA FNDDS**；台灣菜：**衛福部食品營養成分資料庫 TFND** + **香港食物安全中心** + **陽明交大營養分析表** + **fatsecret**，部分台灣菜營養待補)。
這是影像辨識組的新版本；舊版(Food-101 10 道菜 + Nutrition5k 食材路線)完整保留在 `C:\projects\food_project`。

**給其他組**:只要用 `image_module`，說明見 [`image_module/README.md`](image_module/README.md)。加入台灣菜後多了 `has_nutrition`、`no_nutrition` 兩個欄位。

---

## 為什麼改版

| | 舊版(food_project) | 新版(本專案) |
|---|---|---|
| 辨識 | Food-101 10 道菜 + Nutrition5k 114 種食材，兩條路線自動切換 | Food-101 **全部 101 道菜**，只有菜名路線 |
| 營養來源 | 菜名：手填的估計值(待核對)；食材：Nutrition5k 的 USDA 每公克營養 | **USDA FNDDS 2021–2023**，每道菜都記錄 FDC ID 與份量出處 |
| 問題 | 兩條路線互相干擾，台灣便當被拆成美式食材、結果很亂 | 一張照片一道菜，結果穩定；認錯時讓使用者從候選 / 清單改 |

---

## 專案結構

```
food101_fndds/
├── config.py               ← 路徑與參數(大型資料位置 DATA_HOME 也在這)
├── food_utils.py           ← 共用函式
├── requirements.txt
├── data/
│   ├── class_names_zh.csv  ← 101 道菜的中文名(待人工確認；改這裡)
│   ├── fndds_mapping.csv   ← 每道菜對應哪些 FNDDS 食物與份量(待人工確認；改這裡)
│   ├── nutrition.csv       ← 04 產生：Food-101 每道菜一份的營養
│   ├── splits.csv          ← 01 產生：每張照片屬於 train / val / test
│   ├── tw_class_names_zh.csv   ← 101 道台灣菜中文名(待人工確認)
│   ├── tw_nutrition_mapping.csv← 台灣菜 → TFND 的對應與份量出處(人工補資料改這裡)
│   ├── tw_tfnd_raw.csv     ← 從 TFND 抓下來的原始數值(含網址)
│   ├── tw_splits.csv       ← 06 產生：台灣菜 train / val / test
│   └── nutrition_combined.csv  ← 07 產生：200 道菜的營養(image_module 讀這個)
├── models/                 ← food_tw_effnetb0.keras + classes_combined.json(使用中，200 類)；
│                              food101_effnetb0.keras / food101_mobilenetv2.keras + classes.json(101 類，對照)
├── notebooks/
│   ├── 01_資料準備.ipynb
│   ├── 02_特徵抽取與Keras訓練.ipynb
│   ├── 03_sklearn比較.ipynb
│   ├── 04_FNDDS營養對應.ipynb
│   ├── 05_EfficientNet比較.ipynb
│   ├── 06_台灣菜合併與混淆矩陣.ipynb
│   └── 07_台灣菜營養總表.ipynb
├── image_module/           ← 給其他組 import(recognize / compute_nutrition ...)
├── figures/  results/      ← 簡報用的圖與數字(results/results.json)
```

**大型資料不在專案資料夾裡**(避免 OneDrive 同步 5 GB)，預設在 `C:\projects\food101_data\`:
- `raw\food-101\`:Food-101 全部照片(由 `C:\projects\food_project\raw\food-101.tar.gz` 解壓)
- `fndds\`:USDA FNDDS 2021–2023 CSV
- `raw\tw_food_101\`:Taiwanese Food-101(Kaggle `kuantinglai/taiwanese-food-101`，要登入下載 zip 後解壓到這裡)
- `features\`:02 / 05 / 06 抽好的特徵快取
換電腦時設定環境變數 `FOOD101_DATA_DIR` 指到自己的位置。只用 `image_module` 不需要這些資料。

---

## 執行

Python 環境沿用 `C:\projects\food_project\.venv`(Python 3.11)，Jupyter 核心 `food_venv`。

| 順序 | Notebook | 做什麼 | 時間(這台筆電 CPU，實測) |
|---|---|---|---|
| 1 | 01_資料準備 | 切 train / val / test、檢查中文名與營養對應 | 約 1 分鐘 |
| 2 | 02_特徵抽取與Keras訓練 | 抽 101,000 張照片特徵(只做一次)、訓練、評估、存模型 | 第一次見下方；之後讀快取只要幾分鐘 |
| 3 | 03_sklearn比較 | Logistic Regression(GridSearchCV)、KNN vs Keras | 見下方 |
| 4 | 04_FNDDS營養對應 | 算出每道菜一份的營養 → `data/nutrition.csv` | 約 1 分鐘 |
| 5 | 05_EfficientNet比較 | EfficientNetB0 抽特徵(裁正方形)、訓練、和 MobileNetV2 比較 | 第一次約 40 分鐘(抽特徵 28 分鐘) |
| 6 | 06_台灣菜合併與混淆矩陣 | 台灣菜切分、抽特徵、實驗 A/B/C、混淆矩陣、測試集、存 200 類模型 | 第一次約 15 分鐘(抽特徵 6.9 分鐘) |
| 7 | 07_台灣菜營養總表 | 200 道菜對到營養 → `data/nutrition_combined.csv` | 幾秒 |

指令列執行(一定要用 .venv 的 Python):
```powershell
C:\projects\food_project\.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=food_venv notebooks\01_資料準備.ipynb
```

**下載 FNDDS**(已下載過可略過):USDA FoodData Central 下載頁 https://fdc.nal.usda.gov/download-datasets
→「FNDDS 2021-2023 (CSV)」(約 3.2 MB)，解壓到 `C:\projects\food101_data\fndds\`。

---

## 營養怎麼算

1. 每道菜在 FNDDS 找最接近的食物(`data/fndds_mapping.csv`，每列記 FDC ID)；一道菜可以由多個項目組成(例如炸魚薯條 = 炸鱈魚 + 薯條)
2. 份量用 FNDDS 的「Quantity not specified」= USDA 在受訪者沒說吃多少時採用的標準一份(少數例外寫在對應表)
3. 營養 = 每 100 g 數值 × 份量 ÷ 100(Energy、Protein、Total lipid、Carbohydrate by difference)
4. 101 道菜：85 道 FNDDS 有同一道菜(精確)，16 道沒有、用最接近的食物代替(近似，原因寫在 note)

**台灣菜**(07):FNDDS 幾乎沒有台灣菜，先查衛福部食品營養成分資料庫(TFND)，每 100 g 數值 × TFND 的「每單位重」，熱量用 TFND「修正熱量」；
TFND 沒有的菜再查**香港食物安全中心營養資料查詢系統**(每 100 g，沒有每份重量；`data/tw_cfs_raw.csv`)；
再查**陽明交大總務處公告的餐廳營養分析表**(營養師以衛福部資料計算，每個品項有總重與四項營養；`data/tw_nycu_raw.csv`，附 PDF 網址)；
最後才用 **fatsecret 通用條目**(非官方網路營養資料庫，有每 100 g 與「1 份」重量；`data/tw_fatsecret_raw.csv`，每道附網址)
- 台灣菜 99 類(101 道扣掉和 Food-101 合併的酸辣湯、鍋貼)：**完整 60 道**、**待補 39 道**
  - 其中 **19 道的每份重量是估計值**(例如鹽酥雞 150 g、臭豆腐 200 g、小籠包 1 籠 200 g、肉粽 200 g)：它們有每 100 g 營養的出處，但資料庫沒有每份重量，報告前先用常見份量暫填，`portion_source` 標為「估計份量（無出處，報告前暫用）」，使用者可以自己改公克數
- 陽明交大營養分析表補上 6 道：皮蛋豆腐、白菜滷、蛋餅(精確)；爌肉飯(控肉 + 白飯兩列相加)、旗魚黑輪(用滷味店的黑輪)、花枝羹(用魷魚羹湯)(近似)；另外補了牛肉麵 630 g、滷肉飯 250 g、蔥油餅 140 g(蔥抓餅)的每份重量
- 香港資料庫補上 12 道：牛肉麵、滷肉飯、鹽酥雞、蝦仁炒蛋(精確)；炒米粉、臭豆腐、炒泡麵、蝦仁飯、糖醋排骨、芋粿、涼麵、麻花捲(近似，用港式或相近的菜代替，原因寫在 note)
- fatsecret 補上 12 道(含份量)：宮保雞丁、三杯雞、番茄炒蛋、涼拌小黃瓜、魷魚絲、烤地瓜(精確)；雞排、排骨酥湯、砂鍋魚頭、虱目魚肚粥、夜市牛排、麻辣鴨血(近似)。fatsecret 是非官方資料、多為大陸做法，可信度低於前兩個資料庫
- 只採用「熱量、蛋白質、脂肪、碳水四項都有」且有出處的資料；網路熱量表只有熱量、各來源差很多，所以不採用
- 剩下 39 道四個來源都查不到(fatsecret 查到一半開始限制查詢次數，之後可以再試)；這 39 道也填了估計的一份重量(例如刈包 150 g、麻油雞 1 碗 400 g)，讓網頁能顯示份量，但熱量和三大營養素仍是空的
- 香港化驗所(FRL)的碳水是「可獲得碳水化合物」(不含膳食纖維)，TFND 是總碳水化合物，定義略有不同
- 待補清單：`results/07_tw_nutrition_todo.csv`；台灣菜 60 道熱量與 4/9/4 估算的差異中位數 1.1%、最大 8.0%

---

## 目前結果(2026-12-05 實際執行，數字也在 results/results.json)

### 只有 Food-101 101 道菜(01~05)
05 比較後選定 EfficientNetB0 + 裁中間正方形(`models/food101_effnetb0.keras`)；之後 06 加入台灣菜，image_module 改用下方的 200 類模型

| 組合(都是「凍結骨幹抽特徵 + Keras 輸出層」) | 驗證 top-1 | **測試 top-1** | 測試 top-3 | 舊版 10 道菜(101 選 1) |
|---|---|---|---|---|
| MobileNetV2、照片直接壓扁(02) | 57.5% | 62.7% | 80.5% | 71.0% |
| MobileNetV2、裁中間正方形 | 58.1% | 63.6% | 81.1% | 72.4% |
| **EfficientNetB0、裁中間正方形(05，採用)** | **67.3%** | **73.2%** | **88.0%** | **80.4%** |

(測試集 25,250 張；舊版只辨識 10 道菜時是 10 選 1 的 92.4%)

| 項目 | 數字 |
|---|---|
| 資料 | 101 道菜；train 60,600 / val 15,150 / test 25,250 張 |
| 抽特徵(只做一次，CPU) | MobileNetV2 24.5 分鐘、EfficientNetB0 28.3 分鐘 |
| sklearn 比較(MobileNetV2 特徵，測試 top-1) | Keras 62.7%、Logistic Regression 62.7%(GridSearchCV 最佳 C=0.01)、KNN 49.8% |
| 換 EfficientNetB0 後 | 101 道菜中 96 道進步、4 道小幅退步(最多 −2.4 個百分點) |
| 信心度門檻 0.5(EfficientNetB0，驗證集) | 68.0% 的照片有把握，有把握時準確率 84.0%；沒把握時 31.8% → 放進 uncertain |
| 進步最多 | 鵝肝 22% → 53%、檸汁醃海鮮 36% → 58%、韃靼牛肉 36% → 57%、手撕豬肉堡 48% → 69% |
| 仍低於 50% 的菜 | 豬排 36%、蘋果派 42%、義大利餃 45%、干貝 48%、牛排 49% |
| 營養對應 | 精確 85 道、近似 16 道；一份熱量 33~748 kcal(中位數 257 kcal) |
| 速度 | 載入模型約 12 秒，之後每張約 0.6 秒 |

**為什麼要裁正方形**:Food-101 的照片大多是正方形，原本把照片直接壓成 224×224，直式 / 橫式照片會變形(例如一張直式拉麵照被認成越南河粉，拉麵只排第 8)。改成先裁中間正方形後，同一張照片 EfficientNetB0 判成拉麵、信心 70%。

驗證準確率比測試低，是因為驗證集切自官方訓練集；Food-101 官方說明訓練集刻意沒有清理、含有一些標籤雜訊，測試集則經過人工檢查。

### 加入台灣菜(06，image_module 目前使用)

Taiwanese Food-101 官方測試集沒有答案，所以從官方訓練集(20,372 張)每類切 70 / 15 / 15 → train 14,258 / val 3,057 / test 3,057。

| 實驗(驗證集) | 整體 top-1 | macro F1 | Food-101 照片 | 台灣菜照片 |
|---|---|---|---|---|
| A 直接合併(202 類) | 68.7% | 0.723 | 66.9% | 77.2% |
| **B 合併重複的菜(200 類，採用)** | **68.7%** | **0.725** | **66.9%** | **77.6%** |
| C B + 類別平衡 | 68.1% | 0.707 | 65.8% | 80.0% |

- B:台灣 `hot_sour_soup` = Food-101 `hot_and_sour_soup`(酸辣湯)、台灣 `potsticker` = Food-101 `gyoza`(煎餃 / 鍋貼)；依驗證集 macro F1 選 B
- **測試集(B)**:整體 top-1 73.0%、top-3 87.5%、macro F1 0.747；Food-101 照片 72.5%(只有 101 類時 73.2%)、台灣菜照片 77.0%
- 台灣菜低於 50% 的只有麻油雞 41%；較低的還有臭豆腐 50%、小籠包 52%、麻辣鴨血 56%
- 信心度門檻 0.5(驗證集):69% 的照片有把握，有把握時準確率 85%

**混淆矩陣(驗證集，正規化)最常認錯的組合**:小籠包 → 水餃 27.5%、羊肉爐 → 薑母鴨 26.7%、牛排 → 菲力牛排 26.7%、薑母鴨 → 羊肉爐 15.8%、旗魚黑輪 → 炸魚薯條 15.4%、麻油雞 → 薑母鴨 14.3%
(圖：`figures/06_confusion_matrix_top.png`、`figures/06_confused_pairs_before_after.png`；表：`results/06_*.csv`)

注意：台灣菜每類測試照片約 30 張，單道菜的準確率誤差大；照片來自網路，train / test 之間可能有重複或近似的圖(沒有檢查)，台灣菜的數字可能偏樂觀。

---

## 已知限制

- 只有 200 道菜；便當、一盒多樣菜不在類別裡，會被說成其中一道 → 網頁要讓使用者從候選或清單修正
- 加入台灣菜後，有些照片會被認成相似的台灣菜：之前那張直式拉麵照，101 類模型判成拉麵 70%，200 類模型判成涼麵 63%(拉麵排第 4)
- 39 道台灣菜營養待補(只有估計的份量，沒有營養)；另外 19 道台灣菜的每份重量是估計值、沒有出處(見上方「營養怎麼算」)；12 道台灣菜的營養來自非官方的 fatsecret
- 份量用 USDA 標準一份，部分菜偏小(水餃 3 顆、起司 1 片、法拉費 1 顆、韓式拌飯 121 g)，使用者需自行調整
- 16 道菜的營養是近似對應；中文名與對應表都待人工確認
- 只有熱量、蛋白質、脂肪、碳水；沒有鈉、糖、纖維
- 特徵先抽好再訓練，沒有資料增強；骨幹網路沒有微調
- 照片會裁中間正方形，菜偏在照片邊緣時可能被裁掉一部分

## 資料來源

- **Food-101**:Bossard, Guillaumin & Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014
- **Taiwanese Food-101**:Kaggle `kuantinglai/taiwanese-food-101`(GPL 2)
- **衛福部食品營養成分資料庫(新版)**:https://consumer.fda.gov.tw/Food/TFND.aspx?nodeID=178
- **香港食物安全中心 營養資料查詢系統**:https://www.cfs.gov.hk/tc_chi/nutrient/index.php(各菜的食物編號見 `data/tw_cfs_raw.csv`)
- **陽明交大總務處 餐廳營養分析表**:各 PDF 網址見 `data/tw_nycu_raw.csv` 與 `data/tw_nutrition_mapping.csv`
- **fatsecret 通用條目**(非官方):https://www.fatsecret.cn/ (各菜網址見 `data/tw_fatsecret_raw.csv`)
- **USDA FNDDS 2021–2023**:U.S. Department of Agriculture, Agricultural Research Service. FoodData Central, Food and Nutrient Database for Dietary Studies. https://fdc.nal.usda.gov/
