"""
image_module/try_samples.py — 用真實照片實際呼叫 recognize()，印出結果並計時

執行(在專案根目錄)：
    .venv\\Scripts\\python image_module\\try_samples.py              # Food-101、Nutrition5k 測試照片各 3 張 + data/my_photos/
    .venv\\Scripts\\python image_module\\try_samples.py --n 5        # 各 5 張
    .venv\\Scripts\\python image_module\\try_samples.py a.jpg b.jpg  # 只測指定的照片

data/my_photos/ 的結果另存 results/my_photos_results.csv(沒有實際熱量，只記錄辨識結果)
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402
from image_module import recognize, recognizer  # noqa: E402

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def show(r):
    tag = {"dish": "菜名路線", "plate": "食材路線"}[r["route"]]
    print(f"  → {tag}  合計 {r['total']['kcal']} kcal(蛋白 {r['total']['protein_g']} g、"
          f"脂肪 {r['total']['fat_g']} g、碳水 {r['total']['carb_g']} g)")
    for f in r["foods"]:
        mark = "  ?請確認" if f["name"] in r["uncertain"] else ""
        print(f"     {f['name']}({f['name_en']}) 信心 {f['confidence']:.2f}  {f['grams']} g  {f['kcal']} kcal{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    recognizer.preload()
    print(f"載入模型與營養表：{time.time() - t0:.1f} 秒\n")

    items = []  # (說明, 路徑, 真實資訊)
    if args.photos:
        items = [(p, Path(p), "") for p in args.photos]
    else:
        rng = np.random.default_rng(cfg.SEED)
        for c in rng.choice(cfg.CLASSES, args.n, replace=False):
            files = sorted((cfg.DATA_DIR / "test" / c).glob("*.jpg"))
            f = files[rng.integers(len(files))]
            items.append((f"Food-101 測試照片 {f.name}", f, f"正確答案：{cfg.CLASS_ZH[c]}({c})"))
        dishes = pd.read_csv(cfg.N5K_DISHES_CSV, encoding="utf-8-sig")
        ing = pd.read_csv(cfg.N5K_INGREDIENTS_CSV, encoding="utf-8-sig")
        zh = dict(zip(ing.name_en, ing.name_zh))
        test = dishes[(dishes.split == "test") & (dishes.n_ingr >= 3)].sample(args.n, random_state=cfg.SEED)
        if not (ROOT / test.image_path.iloc[0]).exists():
            print("找不到 raw/nutrition5k 的照片(例如桌面副本沒有 raw/),跳過 Nutrition5k 範例\n")
            test = test.iloc[0:0]
        for _, d in test.iterrows():
            truth = [zh[n] for n in ing.name_en if d[n] == 1]
            items.append((f"Nutrition5k 測試盤 {d.dish_id}", ROOT / d.image_path,
                          f"真實：{d.kcal:.0f} kcal / {d.mass_g:.0f} g;食材：{'、'.join(truth)}"))

    my_photos = sorted(p for p in cfg.MY_PHOTOS_DIR.glob("*") if p.suffix.lower() in PHOTO_EXT) \
        if not args.photos else []
    items += [(f"我的照片 {p.name}", p, "") for p in my_photos]

    times, my_rows = [], []
    for label, path, info in items:
        t0 = time.time()
        r = recognize(path)
        times.append(time.time() - t0)
        print(f"【{label}】({times[-1]:.2f} 秒)")
        if info:
            print("  " + info)
        show(r)
        print()
        if path in my_photos:
            my_rows.append({"照片": path.name, "路線": r["route"],
                            "食物": "、".join(f"{f['name']} {f['grams']}g" for f in r["foods"]),
                            "需確認": "、".join(r["uncertain"]), **{f"合計_{k}": v for k, v in r["total"].items()}})

    if times:
        print(f"每張辨識時間：平均 {np.mean(times):.2f} 秒(最慢 {np.max(times):.2f} 秒，CPU)")
    if not args.photos:
        if my_rows:
            out = cfg.RESULT_DIR / "my_photos_results.csv"
            pd.DataFrame(my_rows).to_csv(out, index=False, encoding="utf-8-sig")
            print(f"data/my_photos 共 {len(my_rows)} 張，結果存到 {out.relative_to(ROOT)}")
        else:
            print("data/my_photos/ 目前沒有照片(放進去後重跑本程式即可)")


if __name__ == "__main__":
    main()
