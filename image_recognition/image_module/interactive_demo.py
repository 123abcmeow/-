# 200 道菜(Food-101 + 台灣菜)+ 營養：VSCode 互動視窗(Interactive Window)版
# 用法：右上角核心選 .venv(Python 3.11,不是 3.14)→ 從第一格開始按「Run Cell」
# 換照片：改「步驟 2」的 PHOTO(本機路徑或圖片網址都可以),再按那一格的 Run Cell

# %% 步驟 1:載入(只要跑一次，約 10~15 秒)
import sys
import time
from pathlib import Path

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.py").exists() and (p / "image_module").exists()),
            Path.home() / "OneDrive" / "Desktop" / "food101_fndds")
sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import config as cfg
from food_utils import setup_chinese_font
from image_module import recognize, compute_nutrition, candidates, food_from_name, recognizer

setup_chinese_font()
pd.set_option("display.unicode.east_asian_width", True)
t0 = time.time()
recognizer.preload()
print(f"專案根目錄：{ROOT}\n模型載入完成：{time.time() - t0:.1f} 秒")


def load_photo(src):
    """本機路徑或 http(s) 圖片網址(下載到記憶體，不存檔)"""
    s = str(src).strip()
    if s.lower().startswith(("http://", "https://")):
        import io
        import urllib.request
        req = urllib.request.Request(s, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read(30 * 1024 * 1024)
        except Exception as e:
            raise RuntimeError(f"下載失敗：{e}(有些網站不允許直接下載，請改存到電腦再用路徑)") from None
        try:
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            raise RuntimeError("這個網址不是圖片(可能是網頁)。請在圖片上按右鍵 →「複製圖片網址」") from None
    return Image.open(s).convert("RGB")


def show(img, r, cands=None):
    f = r["foods"][0] if r["foods"] else None
    t = r["total"]
    title = (f"{f['name']}({f['name_en']}) 信心 {f['confidence']:.0%}" if f else "沒有食物") + \
            (" ← 請確認" if r["uncertain"] else "") + \
            f"\n合計 {t['kcal']} kcal / 蛋白 {t['protein_g']} g / 脂肪 {t['fat_g']} g / 碳水 {t['carb_g']} g"
    plt.figure(figsize=(5, 4)); plt.imshow(img); plt.axis("off"); plt.title(title, fontsize=10); plt.show()
    df = pd.DataFrame(r["foods"])[["name", "grams", "kcal", "protein_g", "fat_g", "carb_g"]]
    df.columns = ["菜名", "公克", "熱量", "蛋白質", "脂肪", "碳水"]
    print(df.to_string(index=False, na_rep="-"))
    if r["no_nutrition"]:
        print("沒有營養資料、不計入合計：" + "、".join(r["no_nutrition"]) + "(有每 100 g 資料的菜，填公克數後 compute_nutrition() 就算得出來)")
    if cands:
        print("\n前幾名候選：" + "、".join(f"{c['name']} {c['confidence']:.0%}" for c in cands))


photos = sorted(p for p in cfg.MY_PHOTOS_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
print("data/my_photos 裡的照片：", [p.name for p in photos] or "(沒有)")

# %% 步驟 2:辨識一張照片(換照片就改 PHOTO,再跑這一格)
PHOTO = photos[0] if photos else next((cfg.FOOD101_DIR / "images" / "pork_chop").glob("*.jpg"), None)
PHOTO = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTc8Qf2yBfm3IrrUvk9OSvy26J63tJdkFjSXrMAvucocA&s=10"                # ← 或圖片網址(圖片上按右鍵 →「複製圖片網址」)

img = load_photo(PHOTO)
t0 = time.time()
result = recognize(img)
cands = candidates(img)
print(f"辨識 {time.time() - t0:.2f} 秒")
show(img, result, cands)

# %% 步驟 3:模擬使用者修改 → compute_nutrition() 重算
# 例 1:份量改成 1.5 份(沒有每份重量的菜改成 200 g)
foods = [dict(f) for f in result["foods"]]
foods[0]["grams"] = round(foods[0]["grams"] * 1.5) if foods[0]["grams"] else 200
print(f"份量改成 {foods[0]['grams']} g:", compute_nutrition(foods)["total"])

# 例 2:模型認錯了，使用者改選第 2 名候選
if len(cands) > 1:
    fixed = compute_nutrition([food_from_name(cands[1]["name_en"])])
    print(f"改成「{cands[1]['name']}」:", fixed["total"])
