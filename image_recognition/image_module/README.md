# image_module — 200 道菜影像辨識 + 營養(Food-101 + 台灣菜)

一張餐點照片 → 這是哪一道菜(Food-101 的 101 道 + Taiwanese Food-101 的台灣菜，合併重複後共 200 道)、一份的熱量與三大營養素。
營養來源：Food-101 用 **USDA FNDDS**；台灣菜優先用 **衛福部食品營養成分資料庫(TFND)**，TFND 沒有的再用 **香港食物安全中心營養資料查詢系統**、**陽明交大餐廳營養分析表**，再沒有的用 **fatsecret**(非官方)。每道菜的出處在 `data/nutrition_combined.csv` 的 `source`。
給 **網頁組** 和 **肥胖判斷組** 直接 import 使用。

> **加入台灣菜後的改變(請看第 2 節)**
> - 多了 `foods[].has_nutrition` 與最外層的 `no_nutrition`
> - 部分台灣菜沒有營養資料：`kcal` / `protein_g` / `fat_g` / `carb_g` 是 `None`(有些連 `grams` 也是 `None`)，`total` 只加總有資料的菜
> - 200 道菜中 **161 道**有完整營養(Food-101 101 道 + 台灣菜 60 道)；台灣菜 39 道營養待補
> - 其中 19 道台灣菜的每份重量是估計值(沒有出處，報告前暫用)，每 100 g 營養仍有出處
>
> 其他和之前相同：`route` 永遠是 `"dish"`；選用函式 `candidates()`、`list_foods()`、`food_from_name()`。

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

- 不需要下載資料集、不需要網路；用到的檔案都在專案裡：
  `models/food_tw_effnetb0.keras`、`models/classes_combined.json`、`data/nutrition_combined.csv`
- 模型：EfficientNetB0 + Keras 輸出層(200 類)，測試集 top-1 73.0%、top-3 87.5%(Food-101 照片 72.5%、台灣菜照片 77.0%)；載入約 13 秒，之後每張約 0.4~0.6 秒(CPU)
- 網頁收到的上傳檔案用 `Image.open(...)` 讀成 PIL.Image 再傳進來(Gradio 請設 `gr.Image(type="pil")`)
- 照片會先裁成中間的正方形再辨識(直式照片不會被壓扁)；菜請盡量放在照片中間

---

## 2. `recognize(image) -> dict`

```python
{
    "route": "dish",
    "foods": [
        {"name": "蚵仔煎", "name_en": "oyster omelet", "confidence": 0.99, "grams": 230,
         "kcal": 439.3, "protein_g": 11.3, "fat_g": 23.9, "carb_g": 45.3, "has_nutrition": True},
    ],
    "total": {"kcal": 439.3, "protein_g": 11.3, "fat_g": 23.9, "carb_g": 45.3},
    "uncertain": [],
    "no_nutrition": [],
}
```
沒有每份重量的菜(例如牛肉麵；使用者輸入公克數後 `compute_nutrition()` 就算得出來)：
```python
{"route": "dish",
 "foods": [{"name": "牛肉麵", "name_en": "beef noodles", "confidence": 0.99, "grams": None,
            "kcal": None, "protein_g": None, "fat_g": None, "carb_g": None, "has_nutrition": False}],
 "total": {"kcal": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carb_g": 0.0},
 "uncertain": [], "no_nutrition": ["牛肉麵"]}
```
(營養是 `data/nutrition_combined.csv` 的實際值；confidence 只是範例)

| 欄位 | 型別 | 單位 | 意思 |
|---|---|---|---|
| `route` | str | — | 永遠是 `"dish"`(一張照片一道菜) |
| `foods` | list | — | `recognize()` 回傳 1 道菜；使用者在網頁上加菜後可以多道 |
| `foods[].name` | str | — | 中文菜名(常見譯名，待人工確認) |
| `foods[].name_en` | str | — | 英文菜名，**是查營養的鍵，請不要修改**(要換菜請用 `food_from_name()`) |
| `foods[].confidence` | float | 0~1 | 模型信心度；使用者手動選的菜是 1.0 |
| `foods[].grams` | int 或 None | 公克 | 份量，預設為一份(FNDDS 標準一份 / TFND 每單位重)；沒有每份重量的菜是 `None` |
| `foods[].kcal` / `protein_g` / `fat_g` / `carb_g` | float 或 None | 大卡 / 公克 | 熱量、蛋白質、脂肪、碳水；沒有資料時是 `None` |
| `foods[].has_nutrition` | bool | — | 這道菜有沒有算出營養 |
| `total` | dict | 同上 | **只加總 `has_nutrition` 為 True 的菜** |
| `uncertain` | list[str] | — | 信心度 < `CONF_THRESHOLD`(0.5)的菜名，請網頁顯示「請確認」 |
| `no_nutrition` | list[str] | — | 沒有營養資料的菜名，請網頁顯示「這道菜暫時沒有營養資料」 |

沒有營養資料的菜(見 `data/nutrition_combined.csv` 的 `status`)：
- **待補**(39 道，例如大腸包小腸、麻油雞、薑母鴨、胡椒餅)：四個來源都查不到可用的資料。有估計的一份重量(`grams` / `portion_g` 有值，標為估計)，但熱量和三大營養素是 `None`，改公克數也一樣
- 原本的「缺份量」19 道(例如鹽酥雞、臭豆腐、小籠包、肉粽、蘿蔔糕)已用估計的每份重量補上，現在算「完整」；`portion_source` 標為「估計份量（無出處，報告前暫用）」。目前沒有 `缺份量` 的菜，但程式仍支援：若之後某道菜只有每 100 g 營養，輸入公克數就能算

數值四捨五入到小數 1 位；`grams` 是整數或 None；沒有鈉、糖、纖維。

---

## 3. `compute_nutrition(foods, route=None) -> dict`

使用者**改份量、刪除、換成別道菜、多加一道**之後重新計算，回傳格式同上。

```python
r = recognize(img)
foods = r["foods"]
foods[0]["grams"] = 180                                  # 改份量(缺份量的菜也是這樣補公克數)
foods = [food_from_name("pork chop")]                    # 認錯了，換成豬排(一份)
foods.append(food_from_name("french fries", grams=60))   # 多加一道
new = compute_nutrition(foods)
```

---

## 4. 選用函式

| 函式 | 回傳 | 用途 |
|---|---|---|
| `candidates(image, k=3)` | 前 k 名候選菜(格式同 foods 的一筆) | 200 道菜容易認錯，讓使用者從前幾名挑 |
| `list_foods()` | `[{"name_en", "name", "portion_g", "kcal", "has_nutrition"}, ...]`(200 道；沒有資料的是 None) | 下拉選單 |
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
- 只認得這 200 道菜；便當、一盒多樣菜會被硬說成其中一道 → 請用 `candidates()` / 下拉選單讓使用者修正
- 加入台灣菜後，有些照片反而被認成相似的台灣菜(例：一張直式拉麵照被認成涼麵 63%，拉麵排第 4)；長得像的燉湯、鍋物也常互相認錯(羊肉爐 ↔ 薑母鴨、小籠包 → 水餃)
- 份量用 FNDDS 標準一份 / TFND 每單位重；部分份量偏小(水餃 3 顆、湯圓 1 顆、貢丸 1 粒)，使用者需自行調整
- 營養「近似」的菜是用最接近的食物代替(原因寫在 `data/nutrition_combined.csv` 的 note)；台灣菜中文名與對應都待人工確認
