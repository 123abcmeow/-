"""
image_module/recognizer.py — 200 道菜(Food-101 + 台灣菜)影像辨識 + 營養

給其他組用的函式(和舊版 food_project 的介面相同)：
    recognize(image)                照片 → 菜名、一份的熱量與營養素
    compute_nutrition(foods)        使用者改份量 / 刪除 / 換菜後，重新計算營養
另外提供(選用)：
    candidates(image, k=3)          前 k 名候選菜(讓使用者在網頁上改成正確的菜)
    list_foods()                    200 道菜的清單(英文鍵、中文名、一份公克數)，給下拉選單用
    food_from_name(name_en, grams)  依菜名產生一筆 foods 項目(使用者選了別道菜時用)
    preload()                       先載入模型(網頁啟動時呼叫)

流程：照片 → 裁中間正方形 → models/food_tw_effnetb0.keras(EfficientNetB0 + 輸出層)→ 200 類機率
      → 最高的那道菜 → data/nutrition_combined.csv 查營養
         Food-101:USDA FNDDS 一份；台灣菜：衛福部食品營養成分資料庫(TFND)
      最高機率 < CONF_THRESHOLD 時，菜名放進 uncertain，請使用者確認

沒有營養資料的菜(部分台灣菜)：
    foods[i]["has_nutrition"] = False，kcal / protein_g / fat_g / carb_g 為 None，菜名放進 no_nutrition
    - 「缺份量」的菜(有每 100 g 營養、沒有每份重量)：grams 為 None；使用者輸入公克數後 compute_nutrition() 就算得出來
    - 「待補」的菜：查不到營養，填了公克數也是 None
    total 只加總有營養資料的菜
"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config as cfg  # noqa: E402
from food_utils import image_to_array, center_crop_square  # noqa: E402

NUTRIENT_KEYS = ["kcal", "protein_g", "fat_g", "carb_g"]

_lock = threading.Lock()
_model = None
_tables = None


# ---------- 資料 ----------
def _load_tables():
    """類別順序(models/classes_combined.json)與營養表(data/nutrition_combined.csv)，只讀一次"""
    global _tables
    if _tables is None:
        meta = json.loads(cfg.MODULE_CLASSES_JSON.read_text(encoding="utf-8"))
        classes = meta["classes"] if isinstance(meta, dict) else meta
        df = pd.read_csv(cfg.MODULE_NUTRITION_CSV, encoding="utf-8-sig").set_index("food_name")
        foods = {}
        for c in classes:
            r = df.loc[c]
            has_per100 = pd.notna(r.per100_kcal)
            foods[c.replace("_", " ")] = {
                "name": str(r.name_zh),
                "portion_g": float(r.serving_g) if pd.notna(r.serving_g) else None,
                "per_g": {k: float(r[f"per100_{k}"]) / 100 for k in NUTRIENT_KEYS} if has_per100 else None,
                "status": str(r.status),
            }
        _tables = {"classes": [c.replace("_", " ") for c in classes], "foods": foods}
    return _tables


def _load_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from tensorflow import keras
                _model = keras.models.load_model(cfg.MODEL_PATH)
    return _model


def preload():
    """(選用)先載入模型與營養表"""
    _load_tables()
    _load_model()


# ---------- 共用計算 ----------
def _make_food(name_en, confidence, grams):
    info = _load_tables()["foods"][name_en]
    grams = None if grams is None else max(0, int(round(float(grams))))
    food = {"name": info["name"], "name_en": name_en, "confidence": round(float(confidence), 2), "grams": grams}
    ok = info["per_g"] is not None and grams is not None
    for k in NUTRIENT_KEYS:
        food[k] = round(info["per_g"][k] * grams, 1) if ok else None
    food["has_nutrition"] = ok
    return food


def _total(foods):
    return {k: round(float(sum(f[k] for f in foods if f["has_nutrition"])), 1) for k in NUTRIENT_KEYS}


def _result(foods):
    return {"route": "dish", "foods": foods, "total": _total(foods),
            "uncertain": [f["name"] for f in foods if f["confidence"] < cfg.CONF_THRESHOLD],
            "no_nutrition": [f["name"] for f in foods if not f["has_nutrition"]]}


def _to_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype("uint8")).convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    raise TypeError(f"recognize() 需要 PIL.Image，收到 {type(image).__name__}")


def _probs(image):
    model = _load_model()
    arr = image_to_array(center_crop_square(_to_pil(image)))[None]   # 先裁中間正方形，避免直式照片被壓扁
    return np.asarray(model(arr, training=False))[0]


# ---------- 對外介面 ----------
def recognize(image) -> dict:
    """
    image：PIL.Image。回傳：
    {"route": "dish",
     "foods": [{"name", "name_en", "confidence", "grams", "kcal", "protein_g", "fat_g", "carb_g", "has_nutrition"}],
     "total": {"kcal", "protein_g", "fat_g", "carb_g"},   # 只加總 has_nutrition 的菜
     "uncertain": [信心度低、需要確認的菜名],
     "no_nutrition": [沒有營養資料的菜名]}
    """
    p = _probs(image)
    i = int(p.argmax())
    name_en = _load_tables()["classes"][i]
    return _result([_make_food(name_en, p[i], _load_tables()["foods"][name_en]["portion_g"])])


def compute_nutrition(foods: list, route: str = None) -> dict:
    """
    使用者改份量(grams)、刪除、換成別道菜後，依 foods 重新計算，回傳和 recognize() 同樣格式的 dict。
    foods 每項至少要有 name_en(不可自己改成清單外的名字)與 grams(可為 None)；route 參數保留相容，一律回傳 "dish"。
    """
    new_foods = []
    for f in foods:
        name_en = f["name_en"]
        if name_en not in _load_tables()["foods"]:
            raise KeyError(f"找不到「{name_en}」；可用的菜名見 list_foods()")
        g = f.get("grams")
        new_foods.append(_make_food(name_en, float(f.get("confidence", 1.0)), None if g is None or g == "" else g))
    return _result(new_foods)


def candidates(image, k: int = None) -> list:
    """前 k 名候選菜(預設 config.TOP_K)，每項格式同 foods 的一筆(一份的營養)"""
    k = k or cfg.TOP_K
    p = _probs(image)
    t = _load_tables()
    return [_make_food(t["classes"][i], p[i], t["foods"][t["classes"][i]]["portion_g"]) for i in np.argsort(-p)[:k]]


def list_foods() -> list:
    """200 道菜：[{"name_en", "name", "portion_g", "kcal", "has_nutrition"}]，依中文名排序；沒有資料的欄位是 None"""
    rows = []
    for n, f in _load_tables()["foods"].items():
        ok = f["per_g"] is not None and f["portion_g"] is not None
        rows.append({"name_en": n, "name": f["name"],
                     "portion_g": int(f["portion_g"]) if f["portion_g"] is not None else None,
                     "kcal": round(f["per_g"]["kcal"] * f["portion_g"], 1) if ok else None,
                     "has_nutrition": ok})
    return sorted(rows, key=lambda r: r["name"])


def food_from_name(name_en: str, grams: float = None, confidence: float = 1.0) -> dict:
    """依菜名產生一筆 foods 項目(grams 不給就用一份；沒有每份重量的菜則為 None)；使用者手動選的菜，信心度預設 1.0"""
    t = _load_tables()
    if name_en not in t["foods"]:
        raise KeyError(f"找不到「{name_en}」；可用的菜名見 list_foods()")
    return _make_food(name_en, confidence, grams if grams is not None else t["foods"][name_en]["portion_g"])
