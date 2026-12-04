# 🍜 食物辨識熱量小幫手 — 機器學習期末專題

用 Keras 遷移學習辨識 10 種食物，用 sklearn 做模型比較與營養分群推薦，再用 Gradio 做成網頁。

> **在共編 repo 裡**：這個資料夾是 `image_recognition/`(影像辨識組)。
> 其他組只要用影像辨識模組 → 看 [`image_module/README.md`](image_module/README.md),模型與營養表都已在 repo 裡，不用下載資料集。
> 為了控制 repo 大小，以下**沒有**放進 repo(見 `.gitignore`),要重跑 notebook 才需要：
> `.venv/`(自己用 requirements.txt 建)、`raw/`(Food-101 與 Nutrition5k,依下方步驟下載)、`data/food10/`(notebook 01 產生)、`models/*.npz`(notebook 03/08/10 產生的特徵快取)、`data/my_photos/`(個人照片)。

---

## 專案結構

```
food_project/
├── config.py              ← 全專案設定(食物清單、路徑、參數)：要改東西先看這裡
├── food_utils.py          ← 共用函式(預測、推薦、中文字型)
├── requirements.txt       ← 要安裝的套件
├── data/
│   ├── nutrition.csv      ← 營養對照表(資料組要填)
│   ├── n5k/               ← Nutrition5k 整理後的清單(07 產生；ingredient_zh_names.csv 是中文名對照)
│   └── my_photos/         ← 組員拍的測試照片(執行後自動建立)
├── raw/                   ← 放解壓縮後的 Food-101(要自己建立)、Nutrition5k(下載程式建立)
├── scripts/
│   └── download_nutrition5k.py ← 只下載 Nutrition5k 的俯拍照片與 metadata(約 1.46 GB)
├── image_module/          ← ★ 影像辨識模組：給網頁組、肥胖判斷組 import(說明見 image_module/README.md)
└── notebooks/
    ├── 01_資料準備.ipynb
    ├── 02_Keras訓練.ipynb
    ├── 03_sklearn比較.ipynb
    ├── 04_KMeans推薦.ipynb
    ├── 05_Gradio介面.ipynb
    ├── 06_真實照片測試.ipynb
    ├── 07_Nutrition5k資料準備.ipynb
    ├── 08_食材辨識訓練.ipynb
    ├── 09_食材辨識sklearn比較.ipynb
    └── 10_路線判斷與熱量驗證.ipynb
```

執行後會自動產生 `models/`(模型)、`figures/`(簡報用的圖)、`results/`(準確率等數字)。

---

## 一、環境安裝(只需做一次)

### 1. 安裝 Python 3.11
- 到 python.org 下載 **Python 3.11**(3.12 也可以)
- 安裝第一個畫面要**勾選「Add python.exe to PATH」**

### 2. 安裝 VSCode 擴充套件
在 VSCode 左側「擴充功能」搜尋並安裝:**Python**、**Jupyter**

### 3. 放專案資料夾
- 把整個 `food_project` 資料夾放到**路徑全是英文**的位置，例如 `C:\projects\food_project`
- ⚠️ 路徑有中文或空格時，TensorFlow 偶爾會出錯
- 用 VSCode「檔案 → 開啟資料夾」打開 `food_project`

### 4. 建立虛擬環境並安裝套件
在 VSCode 開啟終端機(Ctrl + `),依序執行:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

安裝大約需要 5–10 分鐘(TensorFlow 比較大)。

確認安裝成功:
```powershell
.venv\Scripts\python -c "import tensorflow as tf; print(tf.__version__)"
```
有印出版本號就代表成功。

### 5. 選擇 notebook 的執行環境
打開任何一個 `.ipynb` → 右上角「選取核心」→「Python 環境」→ 選 **`.venv`**

---

## 二、下載 Food-101(只需做一次)

1. 用瀏覽器下載:`http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz`(約 5GB)
   官方說明頁:https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
2. 在 VSCode 終端機建立 `raw` 資料夾並解壓縮(路徑換成你實際下載的位置):

```powershell
mkdir raw
tar -xzf $HOME\Downloads\food-101.tar.gz -C raw
```

解壓縮後應該是 `raw/food-101/images/` 和 `raw/food-101/meta/`。

---

## 三、執行順序

| 順序 | Notebook | 需要先完成 | 大約時間(CPU) |
|---|---|---|---|
| 1 | 01_資料準備 | Food-101 已解壓縮 | 1–3 分鐘 |
| 2 | 02_Keras訓練 | 01 | 30–60 分鐘 |
| 3 | 05_Gradio介面 | 02 | 先跑起來看看！只會顯示辨識結果 |
| 4 | 04_KMeans推薦 | nutrition.csv 填好 | 1 分鐘 |
| 5 | 05_Gradio介面 | 02、04 | 再跑一次，就有完整功能 |
| 6 | 03_sklearn比較 | 01(最好也跑完 02) | 5–15 分鐘 |
| 7 | 06_真實照片測試 | 02、照片放進 data/my_photos | 1 分鐘 |

每個 notebook 從上到下一格一格執行(Shift + Enter),或按上方「全部執行」。

### 影像辨識模組(食材路線，Nutrition5k)

先下載 Nutrition5k(只抓俯拍 RGB 照片、metadata、官方切分清單，約 1.46 GB，不需要帳號或 gsutil;中斷後重跑會續傳):

```powershell
.venv\Scripts\python scripts\download_nutrition5k.py
```

| 順序 | Notebook | 需要先完成 | 大約時間(CPU,實測) |
|---|---|---|---|
| 8 | 07_Nutrition5k資料準備 | Nutrition5k 已下載 | 約 1 分鐘 |
| 9 | 08_食材辨識訓練 | 07 | 約 2 分鐘(抽特徵 0.9 分鐘，之後重跑直接讀快取) |
| 10 | 09_食材辨識sklearn比較 | 08 | 約 3 分鐘(GridSearchCV) |
| 11 | 10_路線判斷與熱量驗證 | 02、08 | 約 3 分鐘(第一次要抽 Food-101 val/test 特徵) |

- 08、10 選出的門檻會**自動寫回 `config.py`**(`INGREDIENT_THRESHOLD`、`ROUTE_*`、`UNCERTAIN_LOW`),不要手動改
- 改了食材中文名(`data/n5k/ingredient_zh_names.csv`)→ 重跑 07 即可
- 用指令列執行 notebook(一定要用 `.venv` 的 Python,不要用 `python -m jupyter`):

```powershell
.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=food_venv notebooks\07_Nutrition5k資料準備.ipynb
```

- 檢查影像辨識模組：`.venv\Scripts\python image_module\test_contract.py`(介面格式)、`.venv\Scripts\python image_module\try_samples.py`(實際照片)

### 資料來源與授權

- **Food-101**:Bossard, Guillaumin & Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014
- **Nutrition5k**:Thames et al., *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food*, CVPR 2021。
  官方 https://github.com/google-research-datasets/Nutrition5k ,以 Creative Commons 4.0 授權釋出(可分享、改作，需引用)。
  每公克營養來自官方 `ingredients_metadata.csv`(USDA 食品營養資料庫)

```bibtex
@inproceedings{thames2021nutrition5k,
  title={Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food},
  author={Thames, Quin and Karpur, Arjun and Norris, Wade and Xia, Fangting and Panait, Liviu and Weyand, Tobias and Sim, Jack},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={8903--8911},
  year={2021}
}
```

---

## 四、常見要改的地方

| 想做的事 | 改哪裡 |
|---|---|
| 換食物清單 | `config.py` 的 `CLASSES` 和 `CLASS_ZH`,然後**從 01 重新跑** |
| 調整「無法確定」的門檻 | `config.py` 的 `CONF_THRESHOLD` |
| 做微調(fine-tuning) | 02 裡的 `DO_FINE_TUNE = True` |
| 分群數量、群組名稱 | 04 裡的 `K` 和 `CLUSTER_NAMES` |
| 手機也能開網頁 | 05 裡改成 `share=True` |

---

## 五、nutrition.csv 填寫說明

| 欄位 | 意思 | 範例 |
|---|---|---|
| food_name | 英文名稱(可辨識的 10 種必須和 config.py 完全相同) | ramen |
| name_zh | 中文名稱 | 拉麵 |
| serving_g | 一份的重量(公克) | 500 |
| kcal | 一份的熱量 | (查資料填) |
| protein_g / fat_g / carb_g | 一份的蛋白質 / 脂肪 / 碳水(公克) | (查資料填) |
| recognizable | Y = 模型認得;N = 只用來推薦 | Y |

- 已經放好 10 種可辨識的食物，**數值要自己查資料填寫**(例如衛福部食品營養成分資料庫)
- 建議**再加 20–40 種 recognizable = N 的食物**(例如蒸地瓜、烤雞胸、水果沙拉),推薦功能才有東西可以推薦
- 用 Excel 編輯後，**另存新檔選「CSV UTF-8(逗號分隔)」**,中文才不會變亂碼

---

## 六、出錯時

把以下資訊貼給 AI 或組員:
1. 哪一個 notebook、哪一格
2. **完整的錯誤訊息**(從 `Traceback` 到最後一行)
3. 你自己猜的原因

並記錄到「障礙排除紀錄」:問題 → 原因 → 解法(簡報會用到)。

---

## 七、目前執行狀態(2026-11-29 在組員電腦上實際跑過)

| Notebook | 狀態 | 重點結果 |
|---|---|---|
| 01 資料準備 | ✅ | train 6000 / val 1500 / test 2500 |
| 02 Keras 訓練 | ✅ | **測試集準確率 92.36%**,CPU 訓練 16.4 分鐘(未微調) |
| 03 sklearn 比較 | ✅ | Logistic Regression 92.40%、SVM 92.08%、Random Forest 89.48%、KNN 88.32% |
| 04 KMeans 推薦 | ✅ | K = 4(低卡輕食 / 高蛋白低脂 / 炸雞類 / 主食正餐) |
| 05 Gradio 介面 | ✅ | 可啟動，辨識、營養、推薦都正常 |
| 06 真實照片測試 | ⏳ | 需要組員把照片放進 `data/my_photos/` |
| 07 Nutrition5k 資料準備(2026-12-02) | ✅ | 5,006 盤 → 保留 3,242 盤;train 2,286 / val 454 / test 502;114 種食材 |
| 08 食材辨識訓練 | ✅ | 測試集 micro F1 **0.496**(只猜常見食材的基準線 0.281),門檻 0.18 |
| 09 食材 sklearn 比較 | ✅ | Logistic Regression(C=0.003)0.508、Keras 0.496、KNN 0.451、Random Forest 0.438 |
| 10 路線判斷與熱量驗證 | ✅ | 路線平衡準確率 **77.0%**;熱量 MAE **148.8 kcal(平均熱量的 58%)**,基準線(a)168.0、(b)115.4、(c)89.5 |
| image_module 真實版 | ✅ | test_contract 通過；載入約 12 秒，每張約 0.25 秒(CPU) |

環境備註:
- 這台電腦原本只有 Python 3.14(TensorFlow 不支援),所以用 `uv venv .venv --python 3.11` 建立虛擬環境
- 已註冊 notebook 核心「food_project (.venv)」,VSCode 選這個即可
- Windows 上 TensorFlow 不能用 GPU,全部用 CPU 跑
- `raw/` 只解壓縮了 10 個類別;換食物清單時，要從 `raw/food-101.tar.gz` 再解壓縮新的類別
- `data/nutrition.csv` 目前是**估計值**(source 欄標「估計值-待核對」),報告前請資料組用衛福部食品營養成分資料庫核對;空白範本在 `data/nutrition_template.csv`
- `food_utils.py` 的 `recommend()` 改成「同群、熱量較低、營養組成最接近」,避免冰淇淋被推薦燙青菜
