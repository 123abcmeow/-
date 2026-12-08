"""
config.py — Food-101(101 道菜)+ USDA FNDDS 營養 專案的共用設定
所有 notebook 與 image_module 都從這裡取路徑和參數。
"""
import os
from pathlib import Path

# ===== 路徑 =====
ROOT = Path(__file__).resolve().parent            # 專案根目錄(本檔所在資料夾)

# 大型資料放在專案外面(約 5 GB 照片 + 特徵快取)，避免放進 OneDrive / GitHub。
# 換電腦時設定環境變數 FOOD101_DATA_DIR 指到自己的位置即可。
DATA_HOME = Path(os.environ.get("FOOD101_DATA_DIR", r"C:\projects\food101_data"))
FOOD101_DIR = DATA_HOME / "raw" / "food-101"      # 解壓後的 Food-101(images/、meta/)
FNDDS_DIR = DATA_HOME / "fndds" / "FoodData_Central_survey_food_csv_2024-10-31"   # USDA FNDDS 2021-2023 CSV
FEATURE_CACHE = DATA_HOME / "features" / "food101_mobilenetv2_f16.npz"           # 02 抽好的特徵

DATA_DIR = ROOT / "data"
CLASS_NAMES_CSV = DATA_DIR / "class_names_zh.csv"   # 101 道菜的中文名(人工確認後改這裡)
FNDDS_MAPPING_CSV = DATA_DIR / "fndds_mapping.csv"  # 每道菜對應哪些 FNDDS 食物與份量(人工確認後改這裡)
NUTRITION_CSV = DATA_DIR / "nutrition.csv"          # 04 產生：每道菜一份的營養(image_module 讀這個)
SPLITS_CSV = DATA_DIR / "splits.csv"                # 01 產生：每張照片屬於 train / val / test
MY_PHOTOS_DIR = DATA_DIR / "my_photos"              # 自己拍的照片

MODEL_DIR = ROOT / "models"
MOBILENET_MODEL_PATH = MODEL_DIR / "food101_mobilenetv2.keras"   # 02 產生：MobileNetV2 版(照片 → 101 類機率)
EFFNET_MODEL_PATH = MODEL_DIR / "food101_effnetb0.keras"         # 05 產生：EfficientNetB0 版
EFFNET_FEATURE_CACHE = DATA_HOME / "features" / "food101_effnetb0_cc_f16.npz"   # 05 抽好的特徵(裁正方形)
CLASSES_JSON = MODEL_DIR / "classes.json"           # 101 類模型的輸出順序(02 產生)

# ----- 台灣菜(Taiwanese Food-101，Kaggle kuantinglai/taiwanese-food-101)-----
TW_DIR = DATA_HOME / "raw" / "tw_food_101"          # 解壓後的資料夾(含 train/、tw_food_101_train.csv)
TW_CLASS_NAMES_CSV = DATA_DIR / "tw_class_names_zh.csv"     # 101 道台灣菜中文名(待人工確認)
TW_SPLITS_CSV = DATA_DIR / "tw_splits.csv"          # 06 產生：官方測試集沒有答案，從官方訓練集切 train/val/test
TW_NUTRITION_MAPPING_CSV = DATA_DIR / "tw_nutrition_mapping.csv"   # 台灣菜 → 衛福部食品營養成分資料庫(TFND)
TW_TFND_RAW_CSV = DATA_DIR / "tw_tfnd_raw.csv"      # 從 TFND 抓下來的原始數值(含網址)
TW_CFS_RAW_CSV = DATA_DIR / "tw_cfs_raw.csv"        # 從香港食物安全中心營養資料查詢系統抓下來的數值(TFND 沒有的菜)
TW_NYCU_RAW_CSV = DATA_DIR / "tw_nycu_raw.csv"      # 陽明交大總務處公告的餐廳營養分析表(營養師以衛福部資料計算，每品項有總重與四項營養)
TW_FATSECRET_RAW_CSV = DATA_DIR / "tw_fatsecret_raw.csv"   # fatsecret 通用條目(非官方網路營養資料庫；前面都沒有的菜)
TW_FEATURE_CACHE = DATA_HOME / "features" / "tw_effnetb0_cc_f16.npz"
COMBINED_MODEL_PATH = MODEL_DIR / "food_tw_effnetb0.keras"        # 06 產生：Food-101 + 台灣菜
COMBINED_CLASSES_JSON = MODEL_DIR / "classes_combined.json"
TW_MERGE = {"hot_sour_soup": "hot_and_sour_soup",   # 兩個資料集重複的菜 → 合併成同一類(實驗 B、C)
            "potsticker": "gyoza"}
NUTRITION_COMBINED_CSV = DATA_DIR / "nutrition_combined.csv"     # 07 產生：200 道菜的營養(Food-101 用 FNDDS、台灣菜用 TFND)

# ===== image_module 實際使用的檔案 =====
# 05:EfficientNetB0 比 MobileNetV2 準(驗證集 67.3% vs 58.1%)；06:加入台灣菜(實驗 B，200 類)
MODEL_PATH = COMBINED_MODEL_PATH                    # 舊的 101 類版本：EFFNET_MODEL_PATH + CLASSES_JSON + NUTRITION_CSV
MODULE_CLASSES_JSON = COMBINED_CLASSES_JSON
MODULE_NUTRITION_CSV = NUTRITION_COMBINED_CSV

FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"
RESULTS_JSON = RESULT_DIR / "results.json"

# ===== 參數 =====
IMG_SIZE = (224, 224)       # MobileNetV2 輸入大小
SEED = 42
N_VAL_PER_CLASS = 150       # 官方訓練集每類 750 張 → 600 訓練 + 150 驗證；測試集用官方每類 250 張
BATCH_SIZE = 64
CONF_THRESHOLD = 0.5        # 最高機率低於此值 → 菜名放進 uncertain(請使用者確認)；02 會用驗證集檢查
TOP_K = 3                   # candidates() 回傳前幾名候選


def ensure_dirs():
    for d in [DATA_DIR, MY_PHOTOS_DIR, MODEL_DIR, FIGURE_DIR, RESULT_DIR, FEATURE_CACHE.parent]:
        d.mkdir(parents=True, exist_ok=True)
