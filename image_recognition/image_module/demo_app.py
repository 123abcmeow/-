"""
image_module/demo_app.py — 影像辨識組自己測試用的小網頁(不是正式的網頁介面，正式版由網頁組負責)

執行(在專案根目錄)：
    .venv\\Scripts\\python image_module\\demo_app.py
會自動開瀏覽器(http://127.0.0.1:7861)，把照片拖進去就會辨識。
可以在表格裡改「公克」、取消勾選「保留」，再按「重新計算」→ 示範 compute_nutrition()。
結束：在終端機按 Ctrl + C。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from image_module import recognize, compute_nutrition, recognizer  # noqa: E402

COLUMNS = ["保留", "食物", "name_en", "信心度", "公克", "熱量 kcal", "蛋白質 g", "脂肪 g", "碳水 g", "請確認"]
ROUTE_TEXT = {"dish": "🍜 菜名路線(一張照片一道菜)", "plate": "🍱 食材路線(一整盤多樣菜)"}


def to_table(result):
    rows = [[True, f["name"], f["name_en"], f["confidence"], f["grams"], f["kcal"],
             f["protein_g"], f["fat_g"], f["carb_g"], "?" if f["name"] in result["uncertain"] else ""]
            for f in result["foods"]]
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(result, note=""):
    t = result["total"]
    lines = [f"### {ROUTE_TEXT[result['route']]}",
             f"**合計：{t['kcal']} kcal**　蛋白質 {t['protein_g']} g　脂肪 {t['fat_g']} g　碳水 {t['carb_g']} g"]
    if result["uncertain"]:
        lines.append(f"需要確認(信心度低)：{'、'.join(result['uncertain'])} —— 不是的話取消勾選「保留」再重新計算")
    if not result["foods"]:
        lines.append("沒有認出任何食物")
    if note:
        lines.append(note)
    return "\n\n".join(lines)


def on_image(image):
    if image is None:
        return gr.update(value=None), "請上傳照片", None
    result = recognize(image)
    return to_table(result), summary(result), result["route"]


def on_recompute(table, route):
    if route is None or table is None or len(table) == 0:
        return table, "請先上傳照片"
    foods = []
    for _, row in pd.DataFrame(table, columns=COLUMNS).iterrows():
        if str(row["保留"]).strip().lower() not in ("true", "1"):
            continue
        try:
            grams = float(row["公克"])
        except (TypeError, ValueError):
            grams = 0
        foods.append({"name_en": row["name_en"], "grams": grams, "confidence": float(row["信心度"])})
    result = compute_nutrition(foods, route=route)
    return to_table(result), summary(result, "(已依修改後的份量重新計算)")


with gr.Blocks(title="影像辨識模組測試") as demo:
    gr.Markdown("# 🍽️ 影像辨識模組測試\n把餐點照片拖進左邊，右邊顯示路線、食物、份量與熱量。")
    route_state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=2):
            image = gr.Image(type="pil", label="餐點照片(拖曳或點擊上傳)", height=380)
        with gr.Column(scale=3):
            info = gr.Markdown("請上傳照片")
            table = gr.Dataframe(headers=COLUMNS, interactive=True, wrap=True,
                                 datatype=["bool", "str", "str", "number", "number",
                                           "number", "number", "number", "number", "str"],
                                 label="辨識結果(可改「公克」、取消「保留」)")
            recompute = gr.Button("重新計算", variant="primary")
    image.change(on_image, inputs=image, outputs=[table, info, route_state])
    recompute.click(on_recompute, inputs=[table, route_state], outputs=[table, info])


if __name__ == "__main__":
    print("載入模型中(約 10~15 秒)...")
    recognizer.preload()
    demo.launch(server_name="127.0.0.1", server_port=7861, inbrowser="--no-browser" not in sys.argv)
