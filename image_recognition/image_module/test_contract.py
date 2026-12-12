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

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

import config as cfg  # noqa: E402
from image_module import recognize, compute_nutrition, candidates, list_foods, food_from_name  # noqa: E402

NUTRIENTS = ["kcal", "protein_g", "fat_g", "carb_g"]
FOOD_KEYS = {"name", "name_en", "confidence", "grams", "has_nutrition", *NUTRIENTS}


def is_1dp(x):
    return abs(round(x, 1) - x) < 1e-9


def check_food(f, where):
    assert set(f) == FOOD_KEYS, f"{where}:欄位不對 {set(f)}"
    assert type(f["name"]) is str and type(f["name_en"]) is str
    assert type(f["confidence"]) is float and 0.0 <= f["confidence"] <= 1.0
    assert f["grams"] is None or (type(f["grams"]) is int and f["grams"] >= 0), f"{where}.grams={f['grams']}"
    assert type(f["has_nutrition"]) is bool
    for k in NUTRIENTS:
        if f["has_nutrition"]:
            assert type(f[k]) is float and f[k] >= 0 and is_1dp(f[k]), f"{where}.{k}={f[k]}"
        else:
            assert f[k] is None, f"{where}.{k}:沒有營養資料時要是 None"


def check_result(r, where):
    assert isinstance(r, dict) and set(r) == {"route", "foods", "total", "uncertain", "no_nutrition"}, f"{where}:最外層欄位不對"
    assert r["route"] == "dish", f"{where}:route 應該是 dish"
    for i, f in enumerate(r["foods"]):
        check_food(f, f"{where} foods[{i}]")
    assert set(r["total"]) == set(NUTRIENTS)
    for k in NUTRIENTS:
        v = r["total"][k]
        assert type(v) is float and is_1dp(v)
        assert abs(v - round(sum(f[k] for f in r["foods"] if f["has_nutrition"]), 1)) < 0.051, f"{where}:total.{k} 不等於加總"
    names = [f["name"] for f in r["foods"]]
    assert all(type(u) is str and u in names for u in r["uncertain"]), f"{where}:uncertain 必須是 foods 裡的菜名"
    assert r["no_nutrition"] == [f["name"] for f in r["foods"] if not f["has_nutrition"]], f"{where}:no_nutrition 不對"
    json.dumps(r, ensure_ascii=False)


def check_edit(r, where):
    foods = [dict(f) for f in r["foods"]]
    same = compute_nutrition(foods, route=r["route"])
    check_result(same, f"{where} 原樣重算")
    assert same["total"] == r["total"] and same["uncertain"] == r["uncertain"], f"{where}:原樣重算結果應該不變"

    if foods[0]["has_nutrition"]:
        edited = [dict(f) for f in foods]
        edited[0]["grams"] = float(foods[0]["grams"] * 2)
        doubled = compute_nutrition(edited)
        check_result(doubled, f"{where} 份量加倍")
        assert abs(doubled["foods"][0]["kcal"] - foods[0]["kcal"] * 2) <= 0.2

    other = next(f["name_en"] for f in list_foods() if f["has_nutrition"])
    swapped = compute_nutrition([food_from_name(other)])                 # 使用者改成別道菜
    check_result(swapped, f"{where} 換菜")
    assert swapped["foods"][0]["name_en"] == other and swapped["uncertain"] == [] and swapped["no_nutrition"] == []

    both = compute_nutrition(foods + [food_from_name(other, grams=50)])  # 使用者多加一道
    check_result(both, f"{where} 加一道")
    assert len(both["foods"]) == len(foods) + 1

    empty = compute_nutrition([])
    check_result(empty, f"{where} 全部刪除")
    assert all(v == 0.0 for v in empty["total"].values())


def check_no_nutrition():
    """沒有營養資料的台灣菜：待補 / 缺份量"""
    nut = pd.read_csv(cfg.MODULE_NUTRITION_CSV, encoding="utf-8-sig")
    todo = nut[nut.status == "待補"].food_name.iloc[0].replace("_", " ")
    noportion_rows = nut[nut.status == "缺份量"].food_name      # 估計份量補上後可能一道都沒有
    ok = nut[(nut.status == "完整") & (nut.dataset == "台灣菜")].food_name.iloc[0].replace("_", " ")

    r = compute_nutrition([food_from_name(todo), food_from_name(ok)])
    check_result(r, "待補 + 完整")
    assert r["foods"][0]["kcal"] is None and r["no_nutrition"] == [r["foods"][0]["name"]]
    assert r["total"]["kcal"] == r["foods"][1]["kcal"], "total 只加總有營養資料的菜"
    r2 = compute_nutrition([food_from_name(todo, grams=200)])
    assert r2["foods"][0]["kcal"] is None, "待補的菜填了公克數也沒有營養"

    if noportion_rows.empty:
        print(f"沒有營養資料的菜 通過 → 待補：{r['foods'][0]['name']}；缺份量：目前沒有(份量都已補上)")
        return
    f = food_from_name(noportion_rows.iloc[0].replace("_", " "))
    assert f["grams"] is None and f["kcal"] is None
    f["grams"] = 150                                                     # 使用者輸入公克數
    r3 = compute_nutrition([f])
    check_result(r3, "缺份量 + 輸入公克")
    assert r3["foods"][0]["has_nutrition"] and r3["no_nutrition"] == []
    print(f"沒有營養資料的菜 通過 → 待補：{r['foods'][0]['name']}；缺份量：{f['name']} 輸入 150 g → {r3['foods'][0]['kcal']} kcal")


def main():
    images = {"純色測試圖": Image.new("RGB", (640, 480), (200, 160, 120))}
    for d, c in [(cfg.FOOD101_DIR / "images", "ramen"), (cfg.FOOD101_DIR / "images", "pork_chop"),
                 (cfg.TW_DIR / "train", "beef_noodles"), (cfg.TW_DIR / "train", "oyster_omelet")]:
        if (d / c).exists():
            f = sorted((d / c).glob("*.jp*g"))[0]
            images[f"{c}/{f.name}"] = Image.open(f)
    for p in sys.argv[1:]:
        images[p] = Image.open(p)

    foods = list_foods()
    assert len(foods) == 200 and all({"name_en", "name", "portion_g", "kcal", "has_nutrition"} == set(f) for f in foods)
    print(f"list_foods():{len(foods)} 道，有完整營養 {sum(f['has_nutrition'] for f in foods)} 道")
    check_no_nutrition()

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
              f"{f['kcal']} kcal  uncertain={r['uncertain']}  no_nutrition={r['no_nutrition']}  候選：{[c['name'] for c in cand]}")

    print("\n✅ 介面合約檢查全部通過")


if __name__ == "__main__":
    main()
