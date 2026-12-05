import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# 載入包含前處理 (OneHotEncoder + StandardScaler) 的模型 Pipeline
model = joblib.load("Obesity-RF.pkl")

# 與 obesity_pipeline.py 完全一致的欄位順序
NUM_COLS = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT_COLS = [
    "Gender",
    "CALC",
    "FAVC",
    "SCC",
    "SMOKE",
    "family_history_with_overweight",
    "CAEC",
    "MTRANS",
]
FEATURES = NUM_COLS + CAT_COLS

# 英文類別對應中文說明
LABEL_MAP = {
    "Insufficient_Weight": "體重過輕 (Insufficient Weight)",
    "Normal_Weight": "正常體重 (Normal Weight)",
    "Overweight_Level_I": "過重第一級 (Overweight Level I)",
    "Overweight_Level_II": "過重第二級 (Overweight Level II)",
    "Obesity_Type_I": "肥胖第一型 (Obesity Type I)",
    "Obesity_Type_II": "肥胖第二型 (Obesity Type II)",
    "Obesity_Type_III": "肥胖第三型 (Obesity Type III)",
}

# 類別順序（方便在畫面上依輕到重排列機率）
ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_label = None
    probabilities = []
    form_data = {}

    if request.method == "POST":
        # 保留使用者剛剛輸入的值，送出後不會清空表單
        form_data = request.form.to_dict()

        # 整理成模型需要的 DataFrame 格式（數值轉 float，類別維持字串）
        input_row = {}
        for col in NUM_COLS:
            input_row[col] = float(request.form[col])
        for col in CAT_COLS:
            input_row[col] = request.form[col]

        df_input = pd.DataFrame([input_row], columns=FEATURES)

        # 進行預測
        pred_raw = model.predict(df_input)[0]
        prediction_label = LABEL_MAP.get(pred_raw, pred_raw)

        # 取得各類別預測機率
        proba_raw = model.predict_proba(df_input)[0]
        proba_dict = dict(zip(model.classes_, proba_raw))

        for cls in ORDER:
            pct = round(proba_dict.get(cls, 0) * 100, 1)
            probabilities.append({
                "key": cls,
                "label": LABEL_MAP[cls],
                "pct": pct,
                "is_top": (cls == pred_raw),
            })

    return render_template(
        "form.html",
        prediction=prediction_label,
        probabilities=probabilities,
        form_data=form_data,
    )


if __name__ == "__main__":
    app.run(debug=True)