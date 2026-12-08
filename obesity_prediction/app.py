import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# 載入 obesity_pipeline.py 第 7 步存下的二分類模型
# （Pipeline 內含 OneHotEncoder + StandardScaler + LogisticRegression(class_weight="balanced")）
model = joblib.load("Obesity-Risk.pkl")

# 與 obesity_pipeline.py 完全一致的欄位（不含 Height / Weight）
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

# 判斷「有風險」的機率門檻（pipeline 最後也是用 0.5）
THRESHOLD = 0.5

# Risk 欄位：0 = 體重過輕或正常，1 = 過重或肥胖
LABEL_MAP = {
    0: "無過重 / 肥胖風險 (Not at risk)",
    1: "有過重 / 肥胖風險 (At risk)",
}
ORDER = [0, 1]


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

        # 取得「有風險 (1)」的機率，再用門檻判斷
        proba_raw = model.predict_proba(df_input)[0]
        proba_dict = dict(zip(model.classes_, proba_raw))
        p_risk = proba_dict[1]
        pred = 1 if p_risk >= THRESHOLD else 0
        prediction_label = LABEL_MAP[pred]

        for cls in ORDER:
            probabilities.append({
                "key": cls,
                "label": LABEL_MAP[cls],
                "pct": round(proba_dict[cls] * 100, 1),
                "is_top": (cls == pred),
            })

    return render_template(
        "form.html",
        prediction=prediction_label,
        probabilities=probabilities,
        form_data=form_data,
        threshold=THRESHOLD,
    )


if __name__ == "__main__":
    # host="0.0.0.0" 讓 GitHub Codespaces 的轉發埠可以連進來
    app.run(host="0.0.0.0", port=5000, debug=True)
