"""
image_module/test_contract.py — 檢查 recognize() / compute_nutrition() 的回傳格式(介面合約)

執行(在專案根目錄)：
    .venv\\Scripts\\python image_module\\test_contract.py
可加照片路徑，用真實照片測：
    .venv\\Scripts\\python image_module\\test_contract.py data\\my_photos\\a.jpg

假資料版、真實版都必須通過；全部通過會印出「✅ 介面合約檢查全部通過」。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from image_module import recognize, compute_nutrition  # noqa: E402
from image_module import recognizer  # noqa: E402

FOOD_KEYS = {"name": str, "name_en": str, "confidence": float, "grams": int,
             "kcal": float, "protein_g": float, "fat_g": float, "carb_g": float}
NUTRIENTS = ["kcal", "protein_g", "fat_g", "carb_g"]


def is_1dp(x):
    """數值是否已四捨五入到小數 1 位"""
    return abs(round(x, 1) - x) < 1e-9


def check_result(r, where):
    """檢查一個 recognize()/compute_nutrition() 的回傳值是否符合格式"""
    assert isinstance(r, dict), f"{where}：回傳值要是 dict"
    assert set(r) == {"route", "foods", "total", "uncertain"}, f"{where}：最外層欄位不對 {set(r)}"
    assert r["route"] in ("dish", "plate"), f"{where}：route 只能是 dish/plate，收到 {r['route']}"
    assert isinstance(r["foods"], list), f"{where}：foods 要是 list"
    if r["route"] == "dish":
        assert len(r["foods"]) <= 1, f"{where}：菜名路線最多一道菜"

    for i, f in enumerate(r["foods"]):
        assert set(f) == set(FOOD_KEYS), f"{where} foods[{i}]：欄位不對 {set(f)}"
        for k, t in FOOD_KEYS.items():
            # bool 是 int 的子類別，要排除；numpy 型別也不行(會讓 json 出錯)
            assert type(f[k]) is t, f"{where} foods[{i}].{k}：要是 {t.__name__}，收到 {type(f[k]).__name__}"
        assert 0.0 <= f["confidence"] <= 1.0, f"{where} foods[{i}]：confidence 要在 0~1"
        assert f["grams"] >= 0, f"{where} foods[{i}]：grams 不能是負的"
        for k in NUTRIENTS:
            assert f[k] >= 0 and is_1dp(f[k]), f"{where} foods[{i}].{k}={f[k]}：要 ≥0 且四捨五入到小數 1 位"

    assert isinstance(r["total"], dict) and set(r["total"]) == set(NUTRIENTS), f"{where}：total 欄位不對"
    for k in NUTRIENTS:
        v = r["total"][k]
        assert type(v) is float and is_1dp(v), f"{where}：total.{k} 要是小數 1 位的 float"
        expect = round(sum(f[k] for f in r["foods"]), 1)
        assert abs(v - expect) < 0.051, f"{where}：total.{k}={v} 不等於 foods 加總 {expect}"

    assert isinstance(r["uncertain"], list) and all(type(u) is str for u in r["uncertain"]), \
        f"{where}：uncertain 要是字串 list"
    names = [f["name"] for f in r["foods"]]
    assert all(u in names for u in r["uncertain"]), f"{where}：uncertain 的食材必須也在 foods 裡"

    json.dumps(r, ensure_ascii=False)  # 必須能轉成 JSON(網頁組可能要傳遞)


def check_edit(r, where):
    """模擬使用者在網頁上改份量、刪食材，檢查 compute_nutrition()"""
    foods = [dict(f) for f in r["foods"]]
    if not foods:
        return
    # 1) 原封不動重算，結果應該一樣
    same = compute_nutrition(foods, route=r["route"])
    check_result(same, f"{where} 原樣重算")
    assert same["total"] == r["total"], f"{where}：原樣重算的 total 應該不變"
    assert same["uncertain"] == r["uncertain"], f"{where}：原樣重算的 uncertain 應該不變"

    # 2) 第一樣份量加倍(網頁的數字欄位常常給 float)，熱量約變 2 倍
    edited = [dict(f) for f in foods]
    edited[0]["grams"] = float(foods[0]["grams"] * 2)
    doubled = compute_nutrition(edited, route=r["route"])
    check_result(doubled, f"{where} 份量加倍")
    assert doubled["foods"][0]["grams"] == foods[0]["grams"] * 2
    assert abs(doubled["foods"][0]["kcal"] - foods[0]["kcal"] * 2) <= 0.2, f"{where}：份量加倍，熱量沒有跟著加倍"

    # 3) 刪掉最後一樣
    removed = compute_nutrition(foods[:-1], route=r["route"])
    check_result(removed, f"{where} 刪除食材")
    assert len(removed["foods"]) == len(foods) - 1

    # 4) 全部刪光
    empty = compute_nutrition([], route=r["route"])
    check_result(empty, f"{where} 全部刪除")
    assert all(v == 0.0 for v in empty["total"].values())

    # 5) 不傳 route 也要能用
    check_result(compute_nutrition(foods), f"{where} 不傳 route")


def show(r):
    print(f"  route={r['route']}  total={r['total']}  uncertain={r['uncertain']}")
    for f in r["foods"]:
        print(f"    {f['name']}({f['name_en']}) 信心 {f['confidence']:.2f}  {f['grams']} g  "
              f"{f['kcal']} kcal  蛋白 {f['protein_g']}  脂肪 {f['fat_g']}  碳水 {f['carb_g']}")


def main():
    images = {"純色測試圖": Image.new("RGB", (640, 480), (200, 160, 120))}
    for p in sys.argv[1:]:
        images[p] = Image.open(p)

    # 假資料版可以切換路線；真實版沒有 FAKE_ROUTE，就只跑一次
    routes = ["plate", "dish"] if hasattr(recognizer, "FAKE_ROUTE") else [None]
    for route in routes:
        if route:
            recognizer.FAKE_ROUTE = route
        for label, img in images.items():
            where = f"[{label}{'' if route is None else ' / 假資料 ' + route}]"
            r = recognize(img)
            check_result(r, where)
            check_edit(r, where)
            print(where, "通過")
            show(r)

    print("\n✅ 介面合約檢查全部通過")


if __name__ == "__main__":
    main()
