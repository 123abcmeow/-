# image_module — 101 道菜影像辨識 + USDA 營養

一張餐點照片 → 這是哪一道菜(Food-101 的 101 道菜)、一份的熱量與三大營養素(USDA FNDDS)。
給 **網頁組(Gradio)** 和 **肥胖判斷組** 直接 import 使用。

> 和舊版(`food_project` 的 image_module)**介面完全相同**：`recognize()`、`compute_nutrition()` 的回傳格式不變。
> 差別：只有菜名路線(`route` 永遠是 `"dish"`)、從 10 道菜擴充到 101 道、營養改用 USDA FNDDS(每道菜都查得到出處)。
> 另外多了幾個選用函式：`candidates()`、`list_foods()`、`food_from_name()`。

---

## 1. 怎麼 import

```python
import sys
sys.path.insert(0, r"C:\你的路徑\food101_fndds")   # 指到專案資料夾

from image_module import recognize, compute_nutrition
from image_module import candidates, list_foods, food_from_name   # 選用
from image_module import recognizer
from PIL import Image

recognizer.preload()                               # (選用)網頁啟動時先載入模型
result = recognize(Image.open("lunch.jpg"))
print(result["total"]["kcal"])
```

- 不需要下載 Food-101、不需要網路；用到的檔案都在專案裡：
  `models/food101_effnetb0.keras`、`models/classes.json`、`data/nutrition.csv`
- 模型：EfficientNetB0 + Keras 輸出層，測試集 top-1 準確率 73.2%、top-3 88.0%；載入約 12 秒，之後每張約 0.6 秒(CPU)
- Gradio 圖片元件請設 `gr.Image(type="pil")`
- 照片會先裁成中間的正方形再辨識(直式照片不會被壓扁)；菜請盡量放在照片中間

---

## 2. `recognize(image) -> dict`

```python
{
    "route": "dish",
    "foods": [
        {"name": "豬排", "name_en": "pork chop", "confidence": 0.81, "grams": 120,
         "kcal": 219.6, "protein_g": 33.0, "fat_g": 9.1, "carb_g": 0.0},
    ],
    "total": {"kcal": 219.6, "protein_g": 33.0, "fat_g": 9.1, "carb_g": 0.0},
    "uncertain": [],
}
```
(營養是 `data/nutrition.csv` 裡豬排一份的實際值；confidence 只是範例)

| 欄位 | 型別 | 單位 | 意思 |
|---|---|---|---|
| `route` | str | — | 永遠是 `"dish"`(一張照片一道菜) |
| `foods` | list | — | `recognize()` 回傳 1 道菜；使用者在網頁上加菜後可以多道 |
| `foods[].name` | str | — | 中文菜名(常見譯名，待人工確認) |
| `foods[].name_en` | str | — | 英文菜名，**是查營養的鍵，請不要修改**(要換菜請用 `food_from_name()`) |
| `foods[].confidence` | float | 0~1 | 模型信心度；使用者手動選的菜是 1.0 |
| `foods[].grams` | int | 公克 | 份量，預設為 USDA FNDDS 的標準一份 |
| `foods[].kcal` / `protein_g` / `fat_g` / `carb_g` | float | 大卡 / 公克 | 熱量、蛋白質、脂肪、碳水 |
| `total` | dict | 同上 | 全部加總 |
| `uncertain` | list[str] | — | 信心度 < `CONF_THRESHOLD`(0.5)的菜名，請網頁顯示「請確認」 |

數值四捨五入到小數 1 位；`grams` 是整數；沒有鈉、糖、纖維。

---

## 3. `compute_nutrition(foods, route=None) -> dict`

使用者**改份量、刪除、換成別道菜、多加一道**之後重新計算，回傳格式同上。

```python
r = recognize(img)
foods = r["foods"]
foods[0]["grams"] = 180                                  # 改份量
foods = [food_from_name("pork chop")]                    # 認錯了，換成豬排(一份)
foods.append(food_from_name("french fries", grams=60))   # 多加一道
new = compute_nutrition(foods)
```

---

## 4. 選用函式

| 函式 | 回傳 | 用途 |
|---|---|---|
| `candidates(image, k=3)` | 前 k 名候選菜(格式同 foods 的一筆) | 101 道菜容易認錯，讓使用者從前幾名挑 |
| `list_foods()` | `[{"name_en", "name", "portion_g", "kcal"}, ...]`(101 道) | 下拉選單 |
| `food_from_name(name_en, grams=None)` | 一筆 foods 項目 | 使用者選了別道菜 |
| `recognizer.preload()` | — | 先載入模型 |

---

## 5. 測試

```powershell
C:\projects\food_project\.venv\Scripts\python image_module\test_contract.py    # 介面格式
C:\projects\food_project\.venv\Scripts\python image_module\demo_app.py         # 測試網頁(拖曳照片)
```
`image_module/interactive_demo.py` 是 VSCode 互動視窗版(按 Run Cell 執行，核心選 `.venv` Python 3.11)。

---

## 6. 準確度與限制

準確率等數字見專案 `README.md` 與 `results/results.json`。
- Food-101 只有這 101 道菜，大多是西式料理；台灣便當、一盒多樣菜會被硬說成其中一道 → 請用 `candidates()` / 下拉選單讓使用者修正
- 份量用 USDA 標準一份；部分菜的標準份量偏小(例如水餃 3 顆、起司 1 片)，見 `data/fndds_mapping.csv` 的 note
- 16 道菜 FNDDS 沒有同名食物，用最接近的代替(`data/nutrition.csv` 的 `match` = 近似)
