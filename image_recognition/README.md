# 🍽️ Food-101 菜名辨識 + USDA 營養(影像辨識組 新版)

一張餐點照片 → 辨識是 **101 道菜**中的哪一道(Keras + EfficientNetB0，測試集準確率 73.2%)→ 從 **USDA FNDDS** 查出一份的熱量、蛋白質、脂肪、碳水。
這是影像辨識組的新版本；舊版(Food-101 10 道菜 + Nutrition5k 食材路線)完整保留在 `C:\projects\food_project`。

**給其他組**:只要用 `image_module`，說明見 [`image_module/README.md`](image_module/README.md)。介面和舊版相同。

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
│   ├── nutrition.csv       ← 04 產生：每道菜一份的營養(image_module 讀這個)
│   └── splits.csv          ← 01 產生：每張照片屬於 train / val / test
├── models/                 ← food101_effnetb0.keras(使用中)、food101_mobilenetv2.keras(對照)、classes.json
├── notebooks/
│   ├── 01_資料準備.ipynb
│   ├── 02_特徵抽取與Keras訓練.ipynb
│   ├── 03_sklearn比較.ipynb
│   ├── 04_FNDDS營養對應.ipynb
│   └── 05_EfficientNet比較.ipynb
├── image_module/           ← 給其他組 import(recognize / compute_nutrition ...)
├── figures/  results/      ← 簡報用的圖與數字(results/results.json)
```

**大型資料不在專案資料夾裡**(避免 OneDrive 同步 5 GB)，預設在 `C:\projects\food101_data\`:
- `raw\food-101\`:Food-101 全部照片(由 `C:\projects\food_project\raw\food-101.tar.gz` 解壓)
- `fndds\`:USDA FNDDS 2021–2023 CSV
- `features\`:02 抽好的特徵快取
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

---

## 目前結果(2026-12-05 實際執行，數字也在 results/results.json)

**image_module 目前使用：EfficientNetB0 + 裁中間正方形**(`models/food101_effnetb0.keras`，由 05 比較後選定)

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

---

## 已知限制

- Food-101 的 101 道菜大多是西式料理；台灣便當、一盒多樣菜不在類別裡，會被說成其中一道 → 網頁要讓使用者從候選或清單修正
- 份量用 USDA 標準一份，部分菜偏小(水餃 3 顆、起司 1 片、法拉費 1 顆、韓式拌飯 121 g)，使用者需自行調整
- 16 道菜的營養是近似對應；中文名與對應表都待人工確認
- 只有熱量、蛋白質、脂肪、碳水；沒有鈉、糖、纖維
- 特徵先抽好再訓練，沒有資料增強；骨幹網路沒有微調
- 照片會裁中間正方形，菜偏在照片邊緣時可能被裁掉一部分

## 資料來源

- **Food-101**:Bossard, Guillaumin & Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014
- **USDA FNDDS 2021–2023**:U.S. Department of Agriculture, Agricultural Research Service. FoodData Central, Food and Nutrient Database for Dietary Studies. https://fdc.nal.usda.gov/
