"""
food_utils.py — 多個 notebook 共用的函式
放在這裡，04(推薦)和 05(介面)就能用同一份程式，不會各寫一套。
"""
import json
import platform

import numpy as np
import pandas as pd
from PIL import Image

from config import (CLASSES, CLASS_ZH, IMG_SIZE, CONF_THRESHOLD, RESULTS_JSON,
                    NUTRITION_CLUSTERED_CSV, CLUSTER_NAMES_JSON)


# ---------- 圖表中文字型 ----------
def setup_chinese_font():
    """讓 matplotlib 能顯示中文(否則中文會變成方塊)"""
    import matplotlib.pyplot as plt
    system = platform.system()
    if system == "Windows":
        fonts = ["Microsoft JhengHei", "Microsoft YaHei"]   # 微軟正黑體
    elif system == "Darwin":
        fonts = ["PingFang TC", "Heiti TC"]
    else:
        fonts = ["Noto Sans CJK TC", "WenQuanYi Zen Hei"]
    plt.rcParams["font.sans-serif"] = fonts + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False   # 負號正常顯示


# ---------- 結果紀錄(給簡報用的數字) ----------
def save_result(key, value):
    """把一個結果(例如測試準確率)寫進 results/results.json"""
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    data[key] = value
    RESULTS_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def update_config(name, value, comment=""):
    """把用驗證集選出的參數寫回 config.py(覆寫同名那一行；沒有就加在檔尾)
    注意：已經 import 的 config 不會自動更新，重新啟動 kernel 才會讀到新值"""
    import re
    from config import ROOT
    path = ROOT / "config.py"
    text = path.read_text(encoding="utf-8")
    line = f"{name} = {value!r}" + (f"  # {comment}" if comment else "")
    pattern = rf"^{re.escape(name)} = .*$"
    if re.search(pattern, text, flags=re.M):
        text = re.sub(pattern, lambda m: line, text, count=1, flags=re.M)
    else:
        text = text.rstrip("\n") + "\n" + line + "\n"
    path.write_text(text, encoding="utf-8")
    print("config.py 已更新：", line)


def load_results():
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


# ---------- 影像辨識 ----------
def predict_image(model, pil_image):
    """
    輸入:Keras 模型、一張 PIL 圖片
    輸出:長度為 10 的機率陣列(順序和 CLASSES 相同)
    """
    img = pil_image.convert("RGB").resize(IMG_SIZE)     # 轉成 RGB 並縮放到 224x224
    arr = np.asarray(img, dtype="float32")              # 轉成數字陣列，數值 0~255
    arr = np.expand_dims(arr, axis=0)                   # 加上 batch 維度 → (1, 224, 224, 3)
    probs = model.predict(arr, verbose=0)[0]            # 模型內部已經包含正規化
    return probs


def image_to_array(pil_image):
    """PIL 圖片 → (224, 224, 3) float32，數值 0~255(和 predict_image 同樣的前處理)"""
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    return np.asarray(img, dtype="float32")


def build_feature_extractor():
    """凍結的 MobileNetV2(imagenet)特徵抽取器：輸入 0~255 圖片，輸出 1280 維特徵
    和 food_model.keras 的骨幹完全相同(同樣的 Rescaling、同樣的 imagenet 權重、沒有微調)"""
    from tensorflow import keras
    from tensorflow.keras import layers
    base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                                          weights="imagenet", pooling="avg")
    base.trainable = False
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)   # 0~255 → -1~1
    outputs = base(x, training=False)
    return keras.Model(inputs, outputs, name="mobilenetv2_features")


def load_dual_model(model_path=None):
    """從 food_model.keras 做出「一次推論、兩個輸出」的模型：
    輸入 0~255 圖片 (n, 224, 224, 3) → [1280 維特徵, Food-101 10 類機率]
    特徵就是 food_model 裡 GlobalAveragePooling 的輸出，和 build_feature_extractor() 相同，
    所以 Nutrition5k 食材模型可以直接接在後面，一張照片只要跑一次 MobileNetV2。
    (資料增強、Dropout 在推論時不作用，不影響結果)"""
    from tensorflow import keras
    from config import MODEL_PATH
    food = keras.models.load_model(model_path or MODEL_PATH)
    gap = next(l for l in food.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    return keras.Model(food.input, [gap.output, food.output], name="dual_food_model")


def top_k(probs, k=3):
    """回傳機率最高的 k 個 (類別英文名, 機率)"""
    idx = np.argsort(probs)[::-1][:k]
    return [(CLASSES[i], float(probs[i])) for i in idx]


def is_confident(probs, threshold=CONF_THRESHOLD):
    return float(np.max(probs)) >= threshold


# ---------- 營養資料與推薦 ----------
def load_clustered_nutrition():
    """讀取 04 產生的分群結果;還沒跑 04 的話回傳 (None, None)"""
    if not NUTRITION_CLUSTERED_CSV.exists():
        return None, None
    df = pd.read_csv(NUTRITION_CLUSTERED_CSV, encoding="utf-8-sig")
    names = {}
    if CLUSTER_NAMES_JSON.exists():
        names = {int(k): v for k, v in
                 json.loads(CLUSTER_NAMES_JSON.read_text(encoding="utf-8")).items()}
    return df, names


def get_nutrition(food_name, df):
    """查一種食物的營養資料，找不到回傳 None"""
    if df is None:
        return None
    rows = df[df["food_name"] == food_name]
    return None if rows.empty else rows.iloc[0]


def recommend(food_name, df, top_n=2):
    """
    找出和 food_name 同一群、熱量比較低，而且營養組成最接近的食物
    (只挑熱量最低的話，冰淇淋可能會被推薦燙青菜，不像「替代品」)
    輸出:DataFrame(依營養相似度由近到遠),沒有的話是空的 DataFrame
    """
    row = get_nutrition(food_name, df)
    if row is None:
        return pd.DataFrame()
    same_cluster = df[(df["cluster"] == row["cluster"]) &       # 同一群
                      (df["food_name"] != food_name) &           # 排除自己
                      (df["kcal"] < row["kcal"])].copy()         # 熱量比較低
    if same_cluster.empty:
        return same_cluster
    # 用標準化後的 4 個營養素算距離(和 KMeans 一樣，避免只看熱量)
    feats = ["kcal", "protein_g", "fat_g", "carb_g"]
    std = df[feats].std().replace(0, 1)
    diff = (same_cluster[feats] - row[feats].astype(float)) / std
    same_cluster["distance"] = np.sqrt((diff ** 2).sum(axis=1))
    return same_cluster.sort_values("distance").head(top_n)


def display_name(food_name):
    """把英文類別名稱轉成「中文 (英文)」"""
    zh = CLASS_ZH.get(food_name)
    return f"{zh} ({food_name})" if zh else food_name
