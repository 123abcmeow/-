"""
image_module/recognizer.py — 影像辨識模組的對外介面(真實版)

其他組只需要用兩個函式：
    recognize(image)         照片 → 路線、食物、份量、熱量、營養素
    compute_nutrition(foods) 使用者改份量 / 刪食物後，重新計算營養
(選用)preload():先載入模型，避免第一位使用者等比較久

流程(一張照片只跑一次 MobileNetV2):
    照片 → food_model.keras 的骨幹 → 1280 維特徵 ─┬→ Food-101 輸出層 → 10 類菜名機率
                                                   └→ n5k_ingredients.keras → 114 種食材機率
    路線判斷(門檻都在 config.py,由 notebooks/10 用驗證集選出):
      1. 認出 ≥ ROUTE_MIN_INGREDIENTS 樣食材(機率 ≥ ROUTE_INGREDIENT_THRESHOLD) → 食材路線 "plate"
      2. 否則 Food-101 最高機率 ≥ ROUTE_DISH_CONF                              → 菜名路線 "dish"
      3. 兩個都沒把握                                                           → 食材路線 "plate"
    菜名路線：營養讀 data/nutrition.csv(一份)
    食材路線：營養讀 data/n5k/ingredients.csv(一般份量 × 每公克營養)
      機率 ≥ INGREDIENT_THRESHOLD           → 有把握的食材
      UNCERTAIN_LOW ≤ 機率 < 門檻           → 也放進 foods(算進 total),名字另外列在 uncertain
      一般份量下熱量 < HIDE_BELOW_KCAL 的食材(鹽、醋等)不列出
"""
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# 讓其他組從任何工作目錄 import 都找得到專案根目錄的 config.py、food_utils.py
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config as cfg  # noqa: E402
from food_utils import image_to_array, load_dual_model  # noqa: E402

# 回傳格式用到的營養欄位(順序固定)
NUTRIENT_KEYS = ["kcal", "protein_g", "fat_g", "carb_g"]

_lock = threading.Lock()
_models = None   # (dual_model, ingredient_model)，第一次呼叫才載入
_tables = None   # 營養資料表，第一次呼叫才讀


# ---------- 營養資料表 ----------
def _load_tables():
    """讀兩張營養表，換算成每公克，只讀一次"""
    global _tables
    if _tables is not None:
        return _tables
    # 菜名路線：只收 Food-101 模型認得的類別(recognizable == "Y")
    df = pd.read_csv(cfg.NUTRITION_CSV, encoding="utf-8-sig")
    df = df[df["recognizable"] == "Y"]
    dish = {}
    for r in df.itertuples():
        g = float(r.serving_g)
        dish[str(r.food_name).replace("_", " ")] = {
            "name": str(r.name_zh), "portion_g": g,
            "per_g": {k: float(getattr(r, k)) / g for k in NUTRIENT_KEYS}}
    # 食材路線
    ing_df = pd.read_csv(cfg.N5K_INGREDIENTS_CSV, encoding="utf-8-sig")
    ing = {}
    for r in ing_df.itertuples():
        ing[str(r.name_en)] = {
            "name": str(r.name_zh), "portion_g": float(r.typical_g),
            "per_g": {"kcal": float(r.kcal_per_g), "protein_g": float(r.protein_per_g),
                      "fat_g": float(r.fat_per_g), "carb_g": float(r.carb_per_g)}}
    labels = ing_df["name_en"].tolist()
    seasoning = np.array([l in cfg.N5K_SEASONINGS for l in labels])
    _tables = {"dish": dish, "plate": ing, "labels": labels, "seasoning": seasoning}
    return _tables


def _lookup(name_en, route):
    """依英文名找營養資料；先找該路線的表，找不到再找另一張(pizza、caesar salad 兩張表都有)"""
    t = _load_tables()
    order = ["dish", "plate"] if route == "dish" else ["plate", "dish"]
    for key in order:
        if name_en in t[key]:
            return t[key][name_en]
    return None


# ---------- 模型 ----------
def _load_models():
    global _models
    if _models is None:
        with _lock:
            if _models is None:
                from tensorflow import keras
                dual = load_dual_model(cfg.MODEL_PATH)
                ing_model = keras.models.load_model(cfg.N5K_MODEL_PATH)
                _models = (dual, ing_model)
    return _models


def preload():
    """(選用)先載入模型與營養表；網頁啟動時呼叫，第一位使用者就不用等"""
    _load_tables()
    _load_models()


# ---------- 共用的計算 ----------
def _make_food(name_en, confidence, grams, route):
    """組出一筆 foods 項目(營養 = 每公克營養 × 公克數)"""
    info = _lookup(name_en, route)
    grams = int(round(float(grams)))
    food = {"name": info["name"], "name_en": name_en,
            "confidence": round(float(confidence), 2), "grams": grams}
    for k in NUTRIENT_KEYS:
        food[k] = round(info["per_g"][k] * grams, 1)
    return food


def _total(foods):
    """total = 各食物營養加總(四捨五入到小數 1 位)"""
    return {k: round(float(sum(f[k] for f in foods)), 1) for k in NUTRIENT_KEYS}


def _uncertain(foods, route):
    """食材路線中，信心度低於門檻的食材名稱(用回傳的 confidence 判斷，重算時結果一致)"""
    if route != "plate":
        return []
    return [f["name"] for f in foods if f["confidence"] < cfg.INGREDIENT_THRESHOLD]


def _to_pil(image):
    """接受 PIL.Image(主要)，也容許 numpy 陣列或檔案路徑"""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype("uint8")).convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    raise TypeError(f"recognize() 需要 PIL.Image，收到 {type(image).__name__}")


def _predict(pil):
    """回傳 (Food-101 10 類機率, 114 種食材機率)"""
    dual, ing_model = _load_models()
    arr = image_to_array(pil)[None]
    feats, food_p = dual(arr, training=False)
    ing_p = ing_model(feats, training=False)
    return np.asarray(food_p)[0], np.asarray(ing_p)[0]


def _decide_route(food_p, ing_p):
    t = _load_tables()
    cols = np.ones(len(ing_p), bool) if cfg.ROUTE_COUNT_SEASONINGS else ~t["seasoning"]
    n_found = int((ing_p[cols] >= cfg.ROUTE_INGREDIENT_THRESHOLD).sum())
    if n_found >= cfg.ROUTE_MIN_INGREDIENTS:
        return "plate"
    if float(food_p.max()) >= cfg.ROUTE_DISH_CONF:
        return "dish"
    return "plate"


# ---------- 對外介面 ----------
def recognize(image) -> dict:
    """
    image：PIL.Image(RGB)。回傳：
    {
        "route": "dish" 或 "plate",
        "foods": [{"name", "name_en", "confidence", "grams", "kcal", "protein_g", "fat_g", "carb_g"}, ...],
        "total": {"kcal", "protein_g", "fat_g", "carb_g"},
        "uncertain": [需要使用者確認的食材中文名, ...],   # 這些食材也在 foods 裡、也算進 total
    }
    """
    pil = _to_pil(image)
    food_p, ing_p = _predict(pil)
    route = _decide_route(food_p, ing_p)
    t = _load_tables()

    if route == "dish":
        i = int(food_p.argmax())
        name_en = cfg.CLASSES[i].replace("_", " ")
        foods = [_make_food(name_en, food_p[i], t["dish"][name_en]["portion_g"], "dish")]
    else:
        foods = []
        for j in np.argsort(-ing_p):
            if ing_p[j] < cfg.UNCERTAIN_LOW:
                break
            name_en = t["labels"][j]
            info = t["plate"][name_en]
            if info["per_g"]["kcal"] * info["portion_g"] < cfg.HIDE_BELOW_KCAL:
                continue   # 鹽、醋這類幾乎沒有熱量的調味料不列出
            foods.append(_make_food(name_en, ing_p[j], info["portion_g"], "plate"))

    return {"route": route, "foods": foods, "total": _total(foods), "uncertain": _uncertain(foods, route)}


def compute_nutrition(foods: list, route: str = None) -> dict:
    """
    使用者在網頁上改份量(grams)或刪除食物後，依 foods 重新計算每樣的營養與 total，
    回傳和 recognize() 同樣格式的 dict。

    foods：recognize() 回傳的 foods(可以改 grams、刪掉項目；name_en 不能改，它是查營養的鍵)
    route：選填，建議直接傳 recognize() 回傳的 route；
           沒給的話，只有 1 道且是 Food-101 菜名 → "dish"，否則 "plate"
    """
    if route is None:
        dish_names = _load_tables()["dish"]
        route = "dish" if len(foods) == 1 and foods[0]["name_en"] in dish_names else "plate"

    new_foods = []
    for f in foods:
        name_en = f["name_en"]
        if _lookup(name_en, route) is None:
            raise KeyError(f"找不到食物「{name_en}」的營養資料(name_en 不可修改)")
        grams = max(0, int(round(float(f.get("grams", 0) or 0))))
        new_foods.append(_make_food(name_en, float(f.get("confidence", 1.0)), grams, route))

    return {"route": route, "foods": new_foods, "total": _total(new_foods),
            "uncertain": _uncertain(new_foods, route)}
