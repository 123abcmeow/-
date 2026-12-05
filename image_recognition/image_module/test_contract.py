"""
image_module/test_contract.py — 檢查 recognize() / compute_nutrition() 等函式的回傳格式(介面合約)

執行(在專案根目錄)：
    C:\\projects\\food_project\\.venv\\Scripts\\python image_module\\test_contract.py
    C:\\projects\\food_project\\.venv\\Scripts\\python image_module\\test_contract.py 照片1.jpg 照片2.jpg
全部通過會印出「✅ 介面合約檢查全部通過」。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

import config as cfg  # noqa: E402
from image_module import recognize, compute_nutrition, candidates, list_foods, food_from_name  # noqa: E402

FOOD_KEYS = {"name": str, "name_en": str, "confidence": float, "grams": int,
             "kcal": float, "protein_g": float, "fat_g": float, "carb_g": float}
NUTRIENTS = ["kcal", "protein_g", "fat_g", "carb_g"]


def is_1dp(x):
    return abs(round(x, 1) - x) < 1e-9


def check_food(f, where):
    assert set(f) == set(FOOD_KEYS), f"{where}:欄位不對 {set(f)}"
    for k, t in FOOD_KEYS.items():
        assert type(f[k]) is t, f"{where}.{k}:要是 {t.__name__}，收到 {type(f[k]).__name__}"
    assert 0.0 <= f["confidence"] <= 1.0 and f["grams"] >= 0
    for k in NUTRIENTS:
        assert f[k] >= 0 and is_1dp(f[k]), f"{where}.{k}={f[k]}"


def check_result(r, where):
    assert isinstance(r, dict) and set(r) == {"route", "foods", "total", "uncertain"}, f"{where}:最外層欄位不對"
    assert r["route"] == "dish", f"{where}:route 應該是 dish"
    assert isinstance(r["foods"], list)
    for i, f in enumerate(r["foods"]):
        check_food(f, f"{where} foods[{i}]")
    assert set(r["total"]) == set(NUTRIENTS)
    for k in NUTRIENTS:
        v = r["total"][k]
        assert type(v) is float and is_1dp(v)
        assert abs(v - round(sum(f[k] for f in r["foods"]), 1)) < 0.051, f"{where}:total.{k} 不等於加總"
    names = [f["name"] for f in r["foods"]]
    assert all(type(u) is str and u in names for u in r["uncertain"]), f"{where}:uncertain 必須是 foods 裡的菜名"
    json.dumps(r, ensure_ascii=False)


def check_edit(r, where):
    foods = [dict(f) for f in r["foods"]]
    same = compute_nutrition(foods, route=r["route"])
    check_result(same, f"{where} 原樣重算")
    assert same["total"] == r["total"] and same["uncertain"] == r["uncertain"], f"{where}:原樣重算結果應該不變"

    edited = [dict(f) for f in foods]
    edited[0]["grams"] = float(foods[0]["grams"] * 2)
    doubled = compute_nutrition(edited)
    check_result(doubled, f"{where} 份量加倍")
    assert abs(doubled["foods"][0]["kcal"] - foods[0]["kcal"] * 2) <= 0.2

    other = list_foods()[0]["name_en"]
    swapped = compute_nutrition([food_from_name(other)])                 # 使用者改成別道菜
    check_result(swapped, f"{where} 換菜")
    assert swapped["foods"][0]["name_en"] == other and swapped["uncertain"] == []

    both = compute_nutrition(foods + [food_from_name(other, grams=50)])  # 使用者多加一道
    check_result(both, f"{where} 加一道")
    assert len(both["foods"]) == len(foods) + 1

    empty = compute_nutrition([])
    check_result(empty, f"{where} 全部刪除")
    assert all(v == 0.0 for v in empty["total"].values())


def main():
    images = {"純色測試圖": Image.new("RGB", (640, 480), (200, 160, 120))}
    test_dir = cfg.FOOD101_DIR / "images"
    for c in ["ramen", "pork_chop"]:
        files = sorted((test_dir / c).glob("*.jpg"))[:1] if test_dir.exists() else []
        for f in files:
            images[f"Food-101 {c}/{f.name}"] = Image.open(f)
    for p in sys.argv[1:]:
        images[p] = Image.open(p)

    foods = list_foods()
    assert len(foods) == 101 and all({"name_en", "name", "portion_g", "kcal"} == set(f) for f in foods)

    for label, img in images.items():
        r = recognize(img)
        check_result(r, f"[{label}]")
        assert len(r["foods"]) == 1, "recognize() 應該只回傳一道菜"
        check_edit(r, f"[{label}]")
        cand = candidates(img)
        assert len(cand) == cfg.TOP_K and cand[0]["name_en"] == r["foods"][0]["name_en"]
        assert all(cand[i]["confidence"] >= cand[i + 1]["confidence"] for i in range(len(cand) - 1))
        for f in cand:
            check_food(f, f"[{label}] candidates")
        f = r["foods"][0]
        print(f"{label} 通過 → {f['name']}({f['name_en']}) 信心 {f['confidence']:.2f}  {f['grams']} g  "
              f"{f['kcal']} kcal  uncertain={r['uncertain']}  候選：{[c['name'] for c in cand]}")

    print("\n✅ 介面合約檢查全部通過")


if __name__ == "__main__":
    main()
