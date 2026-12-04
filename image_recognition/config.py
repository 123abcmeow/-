"""
config.py — 全專案共用的設定
所有 notebook 都會 import 這個檔案，要改食物清單或路徑，只要改這裡就好。
"""
from pathlib import Path

# ===== 路徑設定 =====
# ROOT = 專案根目錄(也就是 config.py 所在的資料夾)
ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "raw" / "food-101"          # 解壓縮後的 Food-101 原始資料
DATA_DIR = ROOT / "data" / "food10"          # 挑出 10 類、切好 train/val/test 的資料
MY_PHOTOS_DIR = ROOT / "data" / "my_photos"  # 組員自己拍的測試照片
NUTRITION_CSV = ROOT / "data" / "nutrition.csv"

MODEL_DIR = ROOT / "models"                  # 訓練好的模型、分群結果
FIGURE_DIR = ROOT / "figures"                # 簡報要用的圖表
RESULT_DIR = ROOT / "results"                # 準確率等數字結果

MODEL_PATH = MODEL_DIR / "food_model.keras"
FEATURES_PATH = MODEL_DIR / "features.npz"
KMEANS_PATH = MODEL_DIR / "kmeans.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
NUTRITION_CLUSTERED_CSV = MODEL_DIR / "nutrition_clustered.csv"
CLUSTER_NAMES_JSON = MODEL_DIR / "cluster_names.json"
RESULTS_JSON = RESULT_DIR / "results.json"

# ===== 食物類別 =====
# 名稱必須和 Food-101 的資料夾名稱一模一樣(英文小寫、底線)
# 全組決定好最終清單後，改這裡即可
CLASSES = [
    "fried_rice",
    "ramen",
    "dumplings",
    "sushi",
    "pizza",
    "hamburger",
    "french_fries",
    "chicken_wings",
    "caesar_salad",
    "ice_cream",
]

# 顯示在介面上的中文名稱
CLASS_ZH = {
    "fried_rice": "炒飯",
    "ramen": "拉麵",
    "dumplings": "水餃",
    "sushi": "壽司",
    "pizza": "披薩",
    "hamburger": "漢堡",
    "french_fries": "薯條",
    "chicken_wings": "雞翅",
    "caesar_salad": "凱薩沙拉",
    "ice_cream": "冰淇淋",
}

# ===== 資料切分 =====
# Food-101 官方:每類 750 張訓練、250 張測試(測試集經過人工檢查，標籤比較乾淨)
# 我們:官方訓練集再切成 600 訓練 + 150 驗證;測試集直接用官方的 250 張
N_TRAIN = 600
N_VAL = 150

# ===== 模型參數 =====
IMG_SIZE = (224, 224)   # MobileNetV2 預設輸入大小
BATCH_SIZE = 32
SEED = 42               # 固定亂數種子，讓每次結果可以重現
EPOCHS = 10
FINE_TUNE_EPOCHS = 5
CONF_THRESHOLD = 0.5    # 最高機率低於這個值，就回答「無法確定」

# ===== Nutrition5k(食材路線) =====
N5K_RAW_DIR = ROOT / "raw" / "nutrition5k"           # scripts/download_nutrition5k.py 下載的位置
N5K_DIR = ROOT / "data" / "n5k"                      # 07 整理好的清單
N5K_ZH_NAMES_CSV = N5K_DIR / "ingredient_zh_names.csv"  # 食材中文名對照(人工確認後改這個檔)
N5K_INGREDIENTS_CSV = N5K_DIR / "ingredients.csv"    # 保留的食材：一般份量、每公克營養
N5K_DISHES_CSV = N5K_DIR / "dishes.csv"              # 每盤：圖片路徑、營養真值、切分、各食材 0/1
N5K_DISH_INGR_CSV = N5K_DIR / "dish_ingredients.csv" # 每盤每種食材的實際重量(長表)

MIN_INGREDIENT_COUNT = 30   # 食材至少出現在幾盤(訓練+驗證)才保留
N5K_MIN_MASS_G = 10         # 總重量 < 10 g 幾乎是空盤，排除
N5K_MAX_MASS_G = 1500       # 總重量 > 1500 g 視為標籤錯誤(有一盤白飯標成 2991 g)
N5K_MAX_KCAL_PER_G = 9.0    # 每公克熱量不可能超過純脂肪的 9 kcal
N5K_GROUP_GAP_SEC = 300     # 逐步掃描分組：相鄰兩次掃描相隔幾秒內才可能是同一盤
N5K_VAL_RATIO = 0.15        # 驗證集約佔全部餐盤的比例(測試集用官方切分)

N5K_FEATURES_PATH = MODEL_DIR / "n5k_features.npz"   # 08 抽好的 MobileNetV2 特徵(重跑直接讀)
N5K_MODEL_PATH = MODEL_DIR / "n5k_ingredients.keras" # 08 訓練的多標籤食材模型(輸入 = 1280 維特徵)
# 看不見、主要靠「這種菜通常會加」猜的調味料；評估時分開統計
N5K_SEASONINGS = ["olive oil", "salt", "pepper", "vinegar", "garlic", "lemon juice"]

# ===== 路線判斷與 uncertain(10 使用) =====
ROUTE_MIN_INGREDIENTS = 2   # 規格：食材模型認出 ≥ 2 樣 → 食材路線
UNCERTAIN_MAX_AVG = 2       # 選 UNCERTAIN_LOW 時，驗證集平均每盤不確定食材不超過幾樣
HIDE_BELOW_KCAL = 1.0       # recognize():一般份量下熱量 < 1 kcal 的食材(鹽、醋等)不列出

# ===== 門檻(由 notebook 用驗證集選出後自動寫回，不要手動改) =====
INGREDIENT_THRESHOLD = 0.18  # 08 覆寫：食材機率 ≥ 這個值才算認出來
ROUTE_INGREDIENT_THRESHOLD = 0.6  # 10 覆寫：路線判斷時，食材機率 ≥ 這個值才算一樣
ROUTE_DISH_CONF = 0.9  # 10 覆寫：Food-101 最高機率 ≥ 這個值才走菜名路線
ROUTE_COUNT_SEASONINGS = False  # 10 覆寫：數 ≥2 樣時是否算調味料
UNCERTAIN_LOW = 0.15  # 10 覆寫：機率介於此值與 INGREDIENT_THRESHOLD 之間 → 放進 uncertain


def ensure_dirs():
    """建立所有輸出資料夾(已存在就略過)"""
    for d in [DATA_DIR, MY_PHOTOS_DIR, MODEL_DIR, FIGURE_DIR, RESULT_DIR, N5K_DIR]:
        d.mkdir(parents=True, exist_ok=True)
