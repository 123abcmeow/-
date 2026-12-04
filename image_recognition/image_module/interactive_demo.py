# 影像辨識模組：VSCode 互動視窗(Interactive Window)版
# 用法：右上角核心選 .venv(Python 3.11,不是 3.14)→ 從第一格開始按「Run Cell」(或 Shift + Enter)
# 換照片：改「步驟 2」的 PHOTO(本機路徑或圖片網址都可以),再按那一格的 Run Cell

# %% 步驟 1:載入(只要跑一次，約 10~15 秒)
import sys
import time
from pathlib import Path

# 找專案根目錄(往上找 config.py;找不到就用 C:\projects\food_project)
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.py").exists()),
            Path(r"C:\projects\food_project"))
sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from config import MY_PHOTOS_DIR, DATA_DIR
from food_utils import setup_chinese_font
from image_module import recognize, compute_nutrition, recognizer

setup_chinese_font()
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)   # 中文欄位對齊
t0 = time.time()
recognizer.preload()
print(f"專案根目錄：{ROOT}")
print(f"模型載入完成：{time.time() - t0:.1f} 秒")


def load_photo(src):
    """讀照片：可以是本機路徑，或 http(s) 圖片網址(會先下載到記憶體，不存檔)"""
    s = str(src).strip()
    if s.lower().startswith(("http://", "https://")):
        import io
        import urllib.request
        req = urllib.request.Request(s, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read(30 * 1024 * 1024)       # 最多讀 30 MB
        except Exception as e:
            raise RuntimeError(f"下載失敗：{e}(有些網站不允許直接下載，請改存到電腦再用路徑)") from None
        try:
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            raise RuntimeError("這個網址不是圖片(可能是網頁)。請在圖片上按右鍵 →「複製圖片網址」") from None
    return Image.open(s).convert("RGB")


def show(img, r):
    """顯示照片和辨識結果"""
    route = {"dish": "菜名路線(一道菜)", "plate": "食材路線(多樣菜)"}[r["route"]]
    t = r["total"]
    plt.figure(figsize=(5, 4))
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"{route}\n合計 {t['kcal']} kcal / 蛋白 {t['protein_g']} g / 脂肪 {t['fat_g']} g / 碳水 {t['carb_g']} g",
              fontsize=10)
    plt.show()
    df = pd.DataFrame(r["foods"])
    if df.empty:
        print("沒有認出任何食物")
        return
    df["請確認"] = df["name"].isin(r["uncertain"]).map({True: "?", False: ""})
    df = df[["name", "confidence", "grams", "kcal", "protein_g", "fat_g", "carb_g", "請確認"]]
    df.columns = ["食物", "信心度", "公克", "熱量", "蛋白質", "脂肪", "碳水", "請確認"]
    print(df.to_string(index=False))


# 有哪些照片可以用
photos = sorted(p for p in MY_PHOTOS_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
print("data/my_photos 裡的照片：", [p.name for p in photos] or "(沒有，先用 Food-101 測試照片示範)")

# %% 步驟 2:辨識一張照片(換照片就改 PHOTO,再跑這一格)
PHOTO = photos[0] if photos else sorted((DATA_DIR / "test" / "ramen").glob("*.jpg"))[0]
# PHOTO = r"C:\Users\user\Pictures\lunch.jpg"                # ← 本機照片路徑
# PHOTO = "https://example.com/lunch.jpg"                    # ← 或圖片網址(圖片上按右鍵 →「複製圖片網址」)

img = load_photo(PHOTO)
t0 = time.time()
result = recognize(img)
print(f"{str(PHOTO)[-60:]}:辨識 {time.time() - t0:.2f} 秒")
show(img, result)

# %% 步驟 3:模擬使用者修改 → compute_nutrition() 重算
foods = [dict(f) for f in result["foods"]]
foods = [f for f in foods if f["name"] not in result["uncertain"]]   # 刪掉「請確認」的食物
if foods:
    foods[0]["grams"] = foods[0]["grams"] * 2                        # 第一樣份量改成 2 倍
new = compute_nutrition(foods, route=result["route"])
print("修改前合計：", result["total"])
print("修改後合計：", new["total"])
show(img, new)

# %% 步驟 4:data/my_photos 全部照片一次辨識
for p in photos:
    r = recognize(Image.open(p))
    names = "、".join(f"{f['name']} {f['grams']}g" for f in r["foods"])
    print(f"{p.name}:{r['route']}  {r['total']['kcal']} kcal  {names}")
if not photos:
    print("data/my_photos 沒有照片")
