# image_module — 影像辨識模組

一張餐點照片 → 這餐有哪些食物、各多少公克、熱量與三大營養素。
給 **網頁組(Gradio)** 和 **肥胖判斷組** 直接 import 使用。

> ✅ **真實版(2026-12-02)**:已換成真實模型。回傳格式和 12-01 的假資料版**完全一樣**，照假資料版寫好的程式不用改。
> (假資料版的 `recognizer.FAKE_ROUTE` 已移除；設定它不會有作用)

---

## 1. 怎麼 import

影像辨識組的資料夾：在共編 repo 裡是 **`image_recognition/`**(影像辨識組自己的電腦上是 `C:\projects\food_project`)。
需要安裝 `image_recognition/requirements.txt` 裡的套件；本模組在 Python 3.11 測試過(Python 3.14 裝不了 TensorFlow)。

```python
import sys
sys.path.insert(0, r"C:\你的路徑\共編repo\image_recognition")   # 指到 image_recognition 資料夾

from image_module import recognize, compute_nutrition
from image_module import recognizer
from PIL import Image

recognizer.preload()                     # (選用)網頁啟動時先載入模型，約 12 秒
result = recognize(Image.open("lunch.jpg"))
print(result["total"]["kcal"])
```

- 不需要先跑任何 notebook，也不需要網路，也不需要下載資料集；用到的檔案都已在 repo 裡：
  `models/food_model.keras`、`models/n5k_ingredients.keras`、`data/nutrition.csv`、`data/n5k/ingredients.csv`
- 模型只在第一次呼叫時載入一次(實測約 12 秒)，之後每張照片約 **0.25 秒**(這台筆電的 CPU)。
  建議網頁啟動時呼叫 `recognizer.preload()`，第一位使用者就不用等。
- Gradio 的圖片元件請設 `gr.Image(type="pil")`，傳進來就是 PIL.Image(numpy 陣列、檔案路徑也接受)。

---

## 2. `recognize(image) -> dict`

輸入：`PIL.Image`(彩色照片)。回傳範例(食材路線)：

```python
{
    "route": "plate",
    "foods": [
        {"name": "橄欖油", "name_en": "olive oil", "confidence": 0.61, "grams": 3,
         "kcal": 26.5, "protein_g": 0.0, "fat_g": 3.0, "carb_g": 0.0},
        {"name": "小番茄", "name_en": "cherry tomatoes", "confidence": 0.16, "grams": 9,
         "kcal": 1.6, "protein_g": 0.1, "fat_g": 0.0, "carb_g": 0.4},
    ],
    "total": {"kcal": 28.1, "protein_g": 0.1, "fat_g": 3.0, "carb_g": 0.4},
    "uncertain": ["小番茄"],
}
```

菜名路線範例：`{"route": "dish", "foods": [{"name": "冰淇淋", "name_en": "ice cream", "confidence": 0.97, "grams": 132, "kcal": 273.0, ...}], "total": {...}, "uncertain": []}`

### 欄位說明

| 欄位 | 型別 | 單位 | 意思 |
|---|---|---|---|
| `route` | str | — | `"dish"`：一張照片一道菜(菜名路線，10 種 Food-101 菜名)；`"plate"`：一整盤多樣菜(食材路線，114 種食材) |
| `foods` | list | — | 認出來的食物，每一樣一個 dict(見下)；可能是空 list(什麼都沒認出來) |
| `foods[].name` | str | — | 中文名稱，顯示給使用者看(食材中文名目前是常見翻譯，待人工確認) |
| `foods[].name_en` | str | — | 英文名稱，**是查營養資料的鍵，請不要修改** |
| `foods[].confidence` | float | 0~1 | 模型的信心度(小數 2 位)。食材路線依信心度由高到低排序 |
| `foods[].grams` | int | 公克 | 份量。菜名路線 = 一份；食材路線 = 該食材在 Nutrition5k 實際重量的中位數(一般份量) |
| `foods[].kcal` | float | 大卡 | 這樣食物的熱量 |
| `foods[].protein_g` | float | 公克 | 蛋白質 |
| `foods[].fat_g` | float | 公克 | 脂肪 |
| `foods[].carb_g` | float | 公克 | 碳水化合物 |
| `total` | dict | 同上 | 整餐加總：`kcal`、`protein_g`、`fat_g`、`carb_g` |
| `uncertain` | list[str] | — | 信心度偏低、需要使用者確認的食物**中文名**(對應 `foods[].name`) |

- 營養數值都四捨五入到小數 1 位；`grams` 是整數；`total` = `foods` 各項加總。
- **`uncertain` 裡的食物同時也在 `foods` 裡，而且有算進 `total`。**
  網頁組顯示「請確認」，使用者按刪除 → 把它從 foods 拿掉，再呼叫 `compute_nutrition()`。
- 菜名路線(`dish`)的 `foods` 只有一道菜，`uncertain` 是空的。
- 一般份量下熱量 < 1 kcal 的調味料(鹽、醋、胡椒、檸檬汁)不會列出(對 total 影響 < 1 kcal)。
- 沒有鈉、糖、纖維等其他營養素。

### 路線怎麼決定(門檻在 `config.py`，由 notebooks/10 用驗證集選出)

1. 食材模型認出 ≥ 2 樣食材(不算橄欖油、鹽等看不見的調味料，機率 ≥ `ROUTE_INGREDIENT_THRESHOLD`) → 食材路線
2. 否則 Food-101 最高機率 ≥ `ROUTE_DISH_CONF` → 菜名路線
3. 兩個都沒把握 → 食材路線

食材路線列出的食材：機率 ≥ `INGREDIENT_THRESHOLD` 的是「有把握」；介於 `UNCERTAIN_LOW` 與門檻之間的放進 `uncertain`。

### 肥胖判斷組：要用的值

一餐的總量就是 `result["total"]`：`kcal`(大卡)、`protein_g`、`fat_g`、`carb_g`(公克)。
請以使用者在網頁上確認/修改後，`compute_nutrition()` 回傳的 `total` 為準。

---

## 3. `compute_nutrition(foods, route=None) -> dict`

使用者在網頁上**改份量**或**刪除食物**後，用這個函式重新計算，回傳格式和 `recognize()` 完全一樣。

```python
result = recognize(img)
foods = result["foods"]

foods[0]["grams"] = 250          # 使用者改份量(給 float 也可以，會四捨五入成整數)
foods = [f for f in foods if f["name"] not in result["uncertain"]]   # 例如：使用者刪掉所有「請確認」的項目

new = compute_nutrition(foods, route=result["route"])
print(new["total"])
```

- `foods`：從 `recognize()` 拿到的 foods，可以改 `grams`、刪掉項目；`name_en` 不能改。
  (目前不支援使用者「新增」不在結果裡的食物；要的話請先跟影像辨識組討論。)
- `route`：選填，**建議直接傳 `result["route"]`**(披薩、凱薩沙拉兩條路線都有，營養不同)。
  不傳時：只有 1 道且是 Food-101 菜名 → `"dish"`，否則 `"plate"`。
- 只會看 `name_en`、`grams`、`confidence`，其他營養欄位會依「每公克營養 × 公克數」重算。
- `uncertain` 依 `confidence` 重新判斷，所以原樣重算時結果不變。
- `grams` 是負數會當成 0；`name_en` 查不到會丟出 `KeyError`；`foods` 是空 list 時 `total` 全是 0。

---

## 4. 測試

在專案根目錄執行：

```powershell
.venv\Scripts\python image_module\test_contract.py                       # 介面格式(欄位、型別、四捨五入、加總、改份量/刪除後重算)
.venv\Scripts\python image_module\test_contract.py data\my_photos\a.jpg  # 加上自己的照片一起檢查
.venv\Scripts\python image_module\try_samples.py                         # Food-101、Nutrition5k 測試照片各 3 張 + data/my_photos/,印出結果與時間
.venv\Scripts\python image_module\demo_app.py                            # 測試用小網頁：拖曳照片辨識，可改份量 / 取消保留後重新計算(Ctrl+C 結束)
```

`image_module/interactive_demo.py` 是 VSCode 互動視窗版(用 `# %%` 分格，按 Run Cell 執行；核心選 `.venv` Python 3.11),可以逐格辨識照片、示範改份量後重算。

---

## 5. 準確度與限制(數字來自 notebooks/08~10 的測試集，詳見 results/results.json)

- 食材辨識、路線判斷、熱量誤差的數字見專案的 `results/results.json` 與 notebooks/08、10。
- Nutrition5k 是美國加州員工餐廳的菜、固定俯拍；台灣便當、斜拍照片的表現會比較差。
- 食材路線的份量用「一般份量」(中位數)，份量偏離一般值越多，熱量誤差越大；網頁上讓使用者改公克數可以修正。
- 菜名路線的營養是 `data/nutrition.csv` 的估計值(待核對)。

---

## 6. 版本紀錄

| 版本 | 內容 |
|---|---|
| 假資料版(2026-12-01) | 介面與格式定案；`recognize()` 回傳固定結果；`compute_nutrition()` 已可依份量重算 |
| 真實版(2026-12-02) | Food-101 菜名模型 + Nutrition5k 食材模型，一次推論、自動判斷路線；新增選用的 `preload()`；不列出 < 1 kcal 的調味料 |
