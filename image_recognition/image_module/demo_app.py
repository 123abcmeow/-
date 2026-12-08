"""
image_module/demo_app.py — 自己測試用的小網頁(正式網頁由網頁組負責)

執行(在專案根目錄)：
    C:\\projects\\food_project\\.venv\\Scripts\\python image_module\\demo_app.py
會自動開瀏覽器(http://127.0.0.1:7862)。把照片拖進去辨識；認錯時從下拉選單改成正確的菜；可改公克數後重新計算。
結束：在終端機按 Ctrl + C。
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from image_module import recognize, compute_nutrition, candidates, list_foods, food_from_name, recognizer  # noqa: E402

COLUMNS = ["菜名", "name_en", "信心度", "公克", "熱量 kcal", "蛋白質 g", "脂肪 g", "碳水 g"]


def _choice_label(f):
    if f["has_nutrition"]:
        info = f"一份 {f['portion_g']} g / {f['kcal']:.0f} kcal"
    elif _has_per100(f["name_en"]):
        info = "份量待補，請輸入公克"
    else:
        info = "營養待補"
    return f"{f['name']}({f['name_en']}，{info})"


def _has_per100(name_en):
    return recognizer._load_tables()["foods"][name_en]["per_g"] is not None


CHOICES = [(_choice_label(f), f["name_en"]) for f in list_foods()]


def to_table(r):
    return pd.DataFrame([[f["name"], f["name_en"], f["confidence"], f["grams"], f["kcal"], f["protein_g"], f["fat_g"], f["carb_g"]]
                         for f in r["foods"]], columns=COLUMNS)


def summary(r, cands=None, note=""):
    t = r["total"]
    lines = [f"### 合計：{t['kcal']} kcal", f"蛋白質 {t['protein_g']} g　脂肪 {t['fat_g']} g　碳水 {t['carb_g']} g"]
    if r["no_nutrition"]:
        names = []
        for f in r["foods"]:
            if not f["has_nutrition"]:
                names.append(f"{f['name']}(請在表格輸入公克數)" if _has_per100(f["name_en"]) and f["grams"] is None
                             else f"{f['name']}(營養資料待補)")
        lines.append("ℹ️ 沒有營養資料、不計入合計：" + "、".join(names))
    if r["uncertain"]:
        lines.append(f"⚠️ 信心度偏低：{'、'.join(r['uncertain'])} —— 不對的話從下面的選單改成正確的菜")
    if cands:
        lines.append("前幾名候選：" + "、".join(f"{c['name']} {c['confidence']:.0%}" for c in cands))
    if note:
        lines.append(note)
    return "\n\n".join(lines)


def on_image(image):
    if image is None:
        return None, "請上傳照片", gr.update(value=None)
    r = recognize(image)
    return to_table(r), summary(r, candidates(image)), gr.update(value=r["foods"][0]["name_en"])


def on_replace(name_en):
    if not name_en:
        return gr.update(), "請先選一道菜"
    r = compute_nutrition([food_from_name(name_en)])
    note = "(已改成你選的菜，份量為一份)" if r["foods"][0]["grams"] is not None else "(已改成你選的菜)"
    return to_table(r), summary(r, note=note)


def _grams(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def on_recompute(table):
    if table is None or len(table) == 0:
        return table, "請先上傳照片"
    foods = [{"name_en": row["name_en"], "grams": _grams(row["公克"]), "confidence": float(row["信心度"])}
             for _, row in pd.DataFrame(table, columns=COLUMNS).iterrows()]
    r = compute_nutrition(foods)
    return to_table(r), summary(r, note="(已依修改後的份量重新計算)")


with gr.Blocks(title="200 道菜營養辨識測試") as demo:
    gr.Markdown("# 🍽️ 200 道菜營養辨識測試\nFood-101 + 台灣菜；營養來自 USDA FNDDS 與衛福部食品營養成分資料庫。把照片拖進左邊。")
    with gr.Row():
        with gr.Column(scale=2):
            image = gr.Image(type="pil", label="餐點照片(拖曳、點擊上傳或 Ctrl+V 貼上)", height=380)
        with gr.Column(scale=3):
            info = gr.Markdown("請上傳照片")
            table = gr.Dataframe(headers=COLUMNS, interactive=True, label="辨識結果(可改「公克」)",
                                 datatype=["str", "str", "number", "number", "number", "number", "number", "number"])
            recompute = gr.Button("依公克數重新計算", variant="primary")
            with gr.Row():
                pick = gr.Dropdown(choices=CHOICES, label="認錯了？改成這道菜", scale=4)
                replace = gr.Button("改成這道菜", scale=1)
    image.change(on_image, inputs=image, outputs=[table, info, pick])
    recompute.click(on_recompute, inputs=table, outputs=[table, info])
    replace.click(on_replace, inputs=pick, outputs=[table, info])


if __name__ == "__main__":
    print("載入模型中(約 10~15 秒)...")
    recognizer.preload()
    demo.launch(server_name="127.0.0.1", server_port=7862, inbrowser="--no-browser" not in sys.argv)
