# 肥胖等級預測：流程照老師的五個步驟，畫圖和訓練合在同一份
#   1 取得資料 → 2 資料清理 → 3 資料切割 → 4 模型選擇與使用 → 5 結果分析與驗證
# VS Code：點每個 "# %%" 上方的 Run Cell，或整份執行 python obesity_pipeline.py
# 需要套件：pandas numpy scikit-learn matplotlib seaborn joblib
# 所有圖存到 figures/，最後的二分類模型存成 Obesity-Risk.pkl
# （這一份取代之前的 obesity_model.py 與 obesity_eda.py）
#
# 修正版：標 [修正] 的地方是這次改過的，原因寫在旁邊
# 第二次修正：標 [修正2] 的地方（評估方式）：
#   (1) 檢查合成資料造成的高估  (2) 保留獨立測試集  (3) Risk 改名為 BMI25（BMI ≥ 25）
#   (4) 不再用類別加權（機率才不會被推高），改用驗證資料選門檻
# 第三次修正：標 [修正3] 的地方（組員檢查後的修正）：
#   (1) 最終模型只從 FINAL_CANDS（不加權的版本）裡選；加權版只留著當對照
#   (2) Brier 的標準誤改用「同一組切分的成對差異」＋重複交叉驗證的修正公式
#   (3) 說清楚測試集曾參與「定題目」的探索，只有選模型／選門檻是獨立的
#   (4) 1b 有資料洩漏，不能當「上限」解讀   (5) 重複列不直接說成同一人重複填答
#   (6) 原始資料的 assert 檢查得更完整     (7) 校正不只看平均預測機率
#   (8) 專題動機改成「推測目前 BMI 是否 ≥ 25」  (9) 用 classes_ 找 BMI25 = 1 的機率欄位
#   (10) 區分「只用 dev 訓練的模型的 test 成績」和「重新用全部資料訓練的部署模型」

# %% 0. import modules
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     cross_validate, cross_val_predict, validation_curve, learning_curve)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score, precision_score,
                             f1_score, classification_report, log_loss, roc_curve, roc_auc_score,
                             brier_score_loss)
from sklearn.calibration import calibration_curve

# [修正] 原本是 warnings.filterwarnings("ignore")，會把「LogReg 沒收斂」這種重要警告也藏起來
#        現在只關掉套件版本更新的 FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)

def save(name, rect=None):
    plt.tight_layout(rect=rect)
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.show()
    plt.close("all")        # 每張圖畫完就關掉，避免下一張畫到同一個畫布上

# ======================================================================
# %% 1. 取得資料（pandas / read_csv / 資料觀察）
# ======================================================================
df = pd.read_csv("ObesityDataSet_raw_and_data_sinthetic.csv")
print(df.head())
df.info()
print(df.describe().T)

# [修正] 原本直接假設「前 498 筆是原始問卷」，現在用資料本身驗證：
#   原始問卷的 FCVC/NCP/CH2O/FAF/TUE 是選項編號（整數），身高只到小數 2 位；
#   SMOTE 合成的資料是兩筆之間內插出來的，大多是長小數。
RAW_N = 498
SCALE_COLS = ["FCVC", "NCP", "CH2O", "FAF", "TUE"]
is_int = df[SCALE_COLS].apply(lambda c: c % 1 == 0).all(axis=1)
h_2dp = ((df["Height"] * 100).round(6) % 1 == 0)
# [修正3] 原本的 assert 只檢查量表是整數，印出來的身高條件沒有真的被檢查；
#   現在三個條件（量表整數、身高 2 位小數、年齡整數）都要成立才算「看起來像原始問卷」
age_int = (df["Age"] % 1 == 0)
looks_raw = is_int & h_2dp & age_int
print("前 498 筆全部是整數量表、身高 2 位小數、年齡整數:", bool(looks_raw[:RAW_N].all()))
print("第 499 筆看起來不像原始問卷:", not bool(looks_raw[RAW_N]))
print("498 筆之後剛好也符合三個條件的列:", int(looks_raw[RAW_N:].sum()), "筆",
      "（位置在中間、前後都是合成資料，所以仍當合成資料處理）")
assert len(df) > RAW_N, "資料筆數不到 498，請檢查 CSV 版本"
assert looks_raw[:RAW_N].all(), "前 498 筆裡有不像原始問卷的列，請檢查 CSV 版本"
assert not looks_raw[RAW_N], "第 499 筆看起來還是原始問卷，分界可能不是 498，請檢查 CSV 版本"
assert not looks_raw[RAW_N:RAW_N + 20].any(), "第 499 筆之後緊接著還有像原始問卷的列，分界可能不是 498"
# 注意：這只能說明資料「符合」前 498 筆是原始問卷的推論，是從資料格式推出來的分界，不是百分之百的證明

df["is_original"] = False
df.loc[:RAW_N - 1, "is_original"] = True

ORDER = ["Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
         "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III"]
MERGE = {"Insufficient_Weight": "Underweight", "Normal_Weight": "Normal",
         "Overweight_Level_I": "Overweight", "Overweight_Level_II": "Overweight",
         "Obesity_Type_I": "Obese", "Obesity_Type_II": "Obese", "Obesity_Type_III": "Obese"}
ORDER4 = ["Underweight", "Normal", "Overweight", "Obese"]

NUM = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
CAT = ["Gender", "CALC", "FAVC", "SCC", "SMOKE", "family_history_with_overweight", "CAEC", "MTRANS"]
FEATURES = NUM + CAT                       # 不含 Height / Weight（避免資料洩漏）
RAW_COLS = list(df.columns[:17])           # CSV 原本的 17 個欄位

# ======================================================================
# %% 2. 資料清理（遺漏值處理 / 重複資料 / 格式轉換）
# ======================================================================
# [修正] 原本畫圖在清理之前，現在先清理再畫圖，圖和模型用的是同一份資料
print(df.isnull().sum())          # 這份資料沒有遺漏值，不用填補

# [修正] 移除完全重複的列（原本沒處理）：共 24 筆
#   原始問卷裡 10 筆、合成資料裡 14 筆（SMOTE 在相同的點之間內插）
#   [修正3] 原始問卷的 10 筆只知道「17 個欄位完全相同」，資料裡沒有填答者編號，
#     無法分辨是同一人重複送出，還是不同人剛好填出一樣的答案（欄位多是選項，撞在一起並非不可能）
#   刪掉的理由是：完全相同的列若同時出現在訓練集和測試集，等於考古題，分數會偏高
#   （若其實是不同人，刪掉會少一點資料；10 筆佔原始資料約 2%，影響不大，但這是取捨，不是確定的錯誤）
#   要放在標記 is_original 之後：keep="first" 會保留排在前面的原始資料
dup = df.duplicated(subset=RAW_COLS)
print("重複列:", int(dup.sum()), "（原始", int((dup & df["is_original"]).sum()),
      "、合成", int((dup & ~df["is_original"]).sum()), "）")
df = df[~dup].reset_index(drop=True)

# 衍生欄位（只拿來畫圖與評估，不會餵進模型）
df["Group4"] = df["NObeyesdad"].map(MERGE)                                   # 四分類
df["Level"] = df["NObeyesdad"].map({n: i for i, n in enumerate(ORDER)})      # 0~6 編號
df["BMI"] = df["Weight"] / df["Height"] ** 2                                 # 只用來觀察
df["Group3"] = df["Group4"].map({"Underweight": "Normal_or_below", "Normal": "Normal_or_below",
                                 "Overweight": "Overweight", "Obese": "Obese"})
# [修正2] 原本叫 Risk（有風險/沒風險），但它其實是「目前 BMI 是否 ≥ 25」：
#   真實資料裡 Normal 的 BMI 是 18.5~24.9、Overweight I 從 25.08 開始，等級就是用身高體重算的 BMI 分的
#   - 標籤 1 = BMI ≥ 25（過重或肥胖），0 = BMI < 25（包含過輕 32 人，過輕本身也是健康問題，不是「沒風險」）
#   - 模型是用生活習慣「推測目前的 BMI 組別」，不是預測未來會不會變胖，也不是醫學上的風險評估
#   - BMI 是用受訪者自己填的身高體重算的
df["BMI25"] = df["Group4"].isin(["Overweight", "Obese"]).astype(int)
_o = df["is_original"]
assert ((df.loc[_o, "BMI"] >= 25) == (df.loc[_o, "BMI25"] == 1)).all(), "真實資料的 BMI 25 切點和等級對不起來"
LABELS2 = ["BMI < 25", "BMI >= 25"]          # 圖上的名稱（0, 1）

# [修正] 所有衍生欄位都建好之後才切出 orig，之後不會再出現「舊的 orig 沒有 Risk 欄位」的問題
orig = df[df["is_original"]]
DATASETS = {"original": orig, "all": df}

print(df["NObeyesdad"].value_counts())
print("清理後 原始:", len(orig), "合成:", len(df) - len(orig), "合計:", len(df))

# 移除模型不用的欄位：Height / Weight（等級本來就是用它們算的，放進去等於洩漏答案）
# 其餘輔助欄位（is_original, Group4, Group3, BMI25, Level, BMI）只拿來畫圖與評估

# 格式轉換：類別欄位轉成 0/1（老師的 get_dummies）
# 注意：這裡只用來算相關係數；訓練時 Pipeline 會自己做同樣的轉換，部署時比較不容易出錯
enc = pd.get_dummies(df[FEATURES + ["Level"]], columns=CAT, dtype=int, drop_first=True)
enc_o = enc[df["is_original"]]
print(enc_o.head())

# %% 2-2. 資料觀察圖（清理後）
# 各等級人數
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, (name, d) in zip(axes, DATASETS.items()):
    sns.countplot(data=d, x="NObeyesdad", order=ORDER, ax=ax, color="#4C78A8")
    ax.set_title(f"Class distribution ({name}, n={len(d)})")
    ax.set_xlabel(""); ax.tick_params(axis="x", rotation=45)
save("01_class_distribution")

# 分布圖（老師的 distplot，新版 seaborn 改用 histplot）與 jointplot
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(orig["Age"], kde=True, ax=axes[0])
sns.histplot(orig["BMI"], kde=True, ax=axes[1])
save("02_distribution_original")

g = sns.jointplot(x=orig["Age"], y=orig["BMI"])
g.savefig("figures/03_jointplot_age_bmi.png", dpi=150)
plt.show()
plt.close("all")

# pairplot：數值欄位兩兩畫圖，顏色是體型組
g = sns.pairplot(orig, vars=NUM, hue="Group4", hue_order=ORDER4, corner=True,
                 diag_kind="hist", plot_kws={"alpha": 0.5, "s": 18})
g.savefig("figures/04_pairplot_original.png", dpi=130)
plt.show()
plt.close("all")

# 老師的 groupby 觀察：每個體型組的各欄位平均
print(orig.groupby("Group4")[NUM].mean().round(2).loc[ORDER4])
for col in CAT:
    print(orig[col].value_counts(), "\n")

# 數值欄位 vs 體型組（箱型圖）
for name, d in DATASETS.items():
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), NUM):
        sns.boxplot(data=d, x="Group4", y=col, order=ORDER4, ax=ax)
        ax.set_title(col); ax.set_xlabel("")
    fig.suptitle(f"Numeric features by weight group ({name})")
    save(f"05_boxplot_numeric_{name}", rect=[0, 0, 1, 0.96])

# 類別欄位 vs 體型組（每個選項裡各組的比例）
CAT_ORDER = {"CALC": ["no", "Sometimes", "Frequently", "Always"],
             "CAEC": ["no", "Sometimes", "Frequently", "Always"]}
for name, d in DATASETS.items():
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.ravel(), CAT):
        ct = pd.crosstab(d[col], d["Group4"], normalize="index").reindex(columns=ORDER4, fill_value=0)
        if col in CAT_ORDER:
            ct = ct.reindex([c for c in CAT_ORDER[col] if c in ct.index])
        ct.plot(kind="bar", stacked=True, ax=ax, legend=False, width=0.8)
        ax.set_title(col); ax.set_xlabel(""); ax.set_ylabel("share")
        ax.tick_params(axis="x", rotation=40)
        plt.setp(ax.get_xticklabels(), ha="right")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4)
    fig.suptitle(f"Weight-group share within each category ({name})")
    save(f"06_categorical_share_{name}", rect=[0, 0.05, 1, 0.96])

# df.corr()：每個欄位和「肥胖等級編號」的相關係數
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True)
for ax, (name, e) in zip(axes, {"original": enc_o, "all": enc}.items()):
    e.corr()["Level"].drop("Level").sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"Correlation with obesity level ({name})")
save("07_corr_with_level")

# 熱圖：把 Height / Weight / BMI 放進來，看它們和等級幾乎直接相關（＝洩漏）
heat_cols = NUM + ["Height", "Weight", "BMI", "Level"]
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, (name, d) in zip(axes, DATASETS.items()):
    sns.heatmap(d[heat_cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax, cbar=name == "all")
    ax.set_title(f"Spearman correlation ({name})")
save("08_correlation_heatmap")

# ======================================================================
# %% 3. 資料切割（訓練 70% / 測試 30%）
# ======================================================================
# 實驗 A：全部資料（含合成）、七分類
XA_train, XA_test, yA_train, yA_test = train_test_split(
    df[FEATURES], df["NObeyesdad"], test_size=0.3, stratify=df["NObeyesdad"], random_state=67)

# 實驗 B：只用原始資料、四分類（原始資料裡肥胖三級只有 3 筆，七分類無法評估）
XB_train, XB_test, yB_train, yB_test = train_test_split(
    orig[FEATURES], orig["Group4"], test_size=0.3, stratify=orig["Group4"], random_state=67)
print("A:", len(XA_train), len(XA_test), " B:", len(XB_train), len(XB_test))

# [修正2] 最終二分類模型的「獨立測試集」：真實資料先切 25% 出來鎖住
#   6-2 比較模型、6-3 選門檻都只用 dev（75%），測試集只在 6-4 用一次，分數才不會因為反覆挑選而偏高
# [修正3] 說清楚「獨立」到哪裡為止：
#   這 122 筆 test 在第 2 步畫圖、第 5 步的實驗 B、第 6 步的階段比較（決定從七分類改成 BMI ≥ 25 二分類）
#   都有被用到，所以「選哪個題目」這件事有看過 test。
#   test 只對 6-2 選模型、6-3 選門檻是獨立的；不能說整個研究流程都沒看過 test，
#   6-4 的成績應該看成「題目定下來之後、模型與門檻的保留集檢驗」，可能比真正的新資料略樂觀
dev, test = train_test_split(orig, test_size=0.25, stratify=orig["BMI25"], random_state=67)
print("真實資料 dev:", len(dev), " test:", len(test),
      " BMI>=25 比例 dev %.3f test %.3f" % (dev["BMI25"].mean(), test["BMI25"].mean()))

# ======================================================================
# %% 4. 模型選擇與使用（Logistic Regression / Random Forest）
# ======================================================================
def make_pipe(model):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("clf", model)])

def get_models():
    return {"LogReg": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(n_estimators=300, random_state=67)}

experiments = {"A (all data, 7 classes)": (XA_train, XA_test, yA_train, yA_test),
               "B (original data, 4 classes)": (XB_train, XB_test, yB_train, yB_test)}
fitted, preds = {}, {}
for exp, (Xtr, Xte, ytr, yte) in experiments.items():
    for mname, m in get_models().items():
        pipe = make_pipe(m).fit(Xtr, ytr)          # lr.fit(X_train, y_train)
        fitted[(exp, mname)] = pipe
        preds[(exp, mname)] = pipe.predict(Xte)    # predictions = lr.predict(X_test)

# ======================================================================
# %% 5. 結果分析與驗證（metrics）
# ======================================================================
rows = []
for (exp, mname), p in preds.items():
    yte = experiments[exp][3]
    rows.append({"experiment": exp, "model": mname,
                 "accuracy": accuracy_score(yte, p),
                 "recall(macro)": recall_score(yte, p, average="macro", zero_division=0),
                 "precision(macro)": precision_score(yte, p, average="macro", zero_division=0),
                 "F1(macro)": f1_score(yte, p, average="macro", zero_division=0)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# 老師講的：類別比例懸殊時，全部猜多數那一邊 accuracy 就會很高
print("實驗 B 永遠猜 Normal 的 accuracy:", round((yB_test == "Normal").mean(), 3))

# [修正2] 實驗 A 的高分是哪裡來的？把測試集分成「原始問卷」和「合成資料」分開算
#   SMOTE 合成資料是用真實資料內插出來的，同一群點的「兄弟」會同時出現在訓練和測試，所以合成的那部分特別好猜
pA = preds[("A (all data, 7 classes)", "RandomForest")]
is_o = df.loc[XA_test.index, "is_original"].values
print("實驗 A Random Forest accuracy：原始問卷 %.3f（%d 筆）、合成資料 %.3f（%d 筆）" % (
    accuracy_score(yA_test[is_o], pA[is_o]), is_o.sum(),
    accuracy_score(yA_test[~is_o], pA[~is_o]), (~is_o).sum()))

# 混淆矩陣（老師的 DataFrame 寫法）+ 熱圖：實驗 B、Random Forest
p = preds[("B (original data, 4 classes)", "RandomForest")]
cm = pd.DataFrame(confusion_matrix(yB_test, p, labels=ORDER4),
                  columns=[f"Predict {c}" for c in ORDER4], index=[f"True {c}" for c in ORDER4])
print(cm)
print(classification_report(yB_test, p, labels=ORDER4, zero_division=0))
plt.figure(figsize=(7, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion matrix: Random Forest, original data, 4 classes")
save("09_confusion_matrix_original")

# 每個欄位的重要度（隨機森林，全部資料、七分類）
rf = fitted[("A (all data, 7 classes)", "RandomForest")]
imp = pd.Series(rf.named_steps["clf"].feature_importances_,
                index=rf.named_steps["pre"].get_feature_names_out()).sort_values()
plt.figure(figsize=(8, 5))
imp.tail(10).plot(kind="barh", title="Top 10 feature importance (no Height/Weight)")
save("10_feature_importance")

# 對照：含身高體重（資料洩漏示範）
Xh = df[FEATURES + ["Height", "Weight"]]
Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(Xh, df["NObeyesdad"], test_size=0.3,
                                              stratify=df["NObeyesdad"], random_state=67)
num_h = NUM + ["Height", "Weight"]
pre_h = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                           ("num", StandardScaler(), num_h)])
ph = Pipeline([("pre", pre_h), ("clf", RandomForestClassifier(n_estimators=300, random_state=67))])
ph.fit(Xh_tr, yh_tr)
print("含身高體重 accuracy:", round(accuracy_score(yh_te, ph.predict(Xh_te)), 3))

# %% 5-2. 「訓練過程」圖（多訓練的差異）
skf = StratifiedKFold(5, shuffle=True, random_state=67)

# (a) 隨機森林：樹的數量 vs 分數
trees = [1, 2, 5, 10, 20, 50, 100, 200, 300]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for ax, (name, d) in zip(axes, DATASETS.items()):
    tr, va = validation_curve(make_pipe(RandomForestClassifier(random_state=67)),
                              d[FEATURES], d["Group4"], param_name="clf__n_estimators",
                              param_range=trees, cv=skf, n_jobs=-1)
    ax.plot(trees, tr.mean(1), "b-o", label="train")
    ax.plot(trees, va.mean(1), "r--o", label="validation (5-fold CV)")
    ax.set_xscale("log"); ax.set_xlabel("number of trees"); ax.set_ylabel("accuracy")
    ax.set_title(f"Trees vs accuracy ({name})"); ax.legend()
save("11_trees_curve")

# (b) 學習曲線：訓練資料越多，分數怎麼變
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for ax, (name, d) in zip(axes, DATASETS.items()):
    sizes, tr, va = learning_curve(make_pipe(RandomForestClassifier(n_estimators=100, random_state=67)),
                                   d[FEATURES], d["Group4"], train_sizes=np.linspace(0.1, 1.0, 8),
                                   cv=skf, n_jobs=-1)
    ax.plot(sizes, tr.mean(1), "b-o", label="train")
    ax.plot(sizes, va.mean(1), "r--o", label="validation (5-fold CV)")
    ax.set_xlabel("training samples"); ax.set_ylabel("accuracy")
    ax.set_title(f"Learning curve ({name})"); ax.legend()
save("12_learning_curve")

# (c) 神經網路一輪一輪訓練（和 Keras 的 loss / accuracy 圖同款，partial_fit 一次 = 1 epoch）
EPOCHS = 100
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ci, (name, d) in enumerate(DATASETS.items()):
    Xtr, Xva, ytr, yva = train_test_split(d[FEATURES], d["Group4"], test_size=0.3,
                                          stratify=d["Group4"], random_state=67)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    Xtr_t, Xva_t = pre.fit_transform(Xtr), pre.transform(Xva)
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), random_state=67)
    h = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
    for _ in range(EPOCHS):
        mlp.partial_fit(Xtr_t, ytr, classes=np.array(ORDER4))
        h["loss"].append(log_loss(ytr, mlp.predict_proba(Xtr_t), labels=mlp.classes_))
        h["val_loss"].append(log_loss(yva, mlp.predict_proba(Xva_t), labels=mlp.classes_))
        h["acc"].append(accuracy_score(ytr, mlp.predict(Xtr_t)))
        h["val_acc"].append(accuracy_score(yva, mlp.predict(Xva_t)))
    ep = range(1, EPOCHS + 1)
    axes[0, ci].plot(ep, h["loss"], "bo-", ms=2, label="Training Loss")
    axes[0, ci].plot(ep, h["val_loss"], "r-", label="Validation Loss")
    axes[0, ci].set_title(f"Loss ({name})"); axes[0, ci].legend()
    axes[1, ci].plot(ep, h["acc"], "b-", label="Training Acc")
    axes[1, ci].plot(ep, h["val_acc"], "r--", label="Validation Acc")
    axes[1, ci].set_title(f"Accuracy ({name})"); axes[1, ci].set_xlabel("Epochs")
    axes[1, ci].legend()
save("13_mlp_epochs")

# ======================================================================
# %% 6. 模型調整過程：七分類 → 二分類（一次只改一件事，看每一步的差別）
# ======================================================================
# 為什麼要調整？前面發現：
#   (1) 含合成資料的分數是被墊高的   (2) 真實資料裡肥胖二級只有 11 筆、三級只有 3 筆
#   (3) [修正3] 介面的用途是「依生活習慣推測使用者目前的 BMI 是否 ≥ 25（過重或肥胖）」，
#       只需要兩組；模型看不到任何一餐的內容，不能判斷「這餐適不適合我」，也不是醫學上的風險評估
# 所以一步一步把問題簡化，並且每一步都用同一種評估方式（重複交叉驗證）比較。
# （Group3 / BMI25 欄位已在第 2 步建立，orig 也已包含它們）
cv_prog = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=67)

# [修正2] 加一個 1b：訓練時放合成資料，但「只用真實問卷測試」
#   階段 1 的測試 fold 裡大多是合成資料，合成資料是由真實資料內插出來的，和訓練集裡的點非常像（跨 fold 洩漏），
#   所以 0.85 不代表模型對真人有用。1b 把合成資料只放在訓練那一邊，測試只看真實問卷。
# [修正3] 1b 的解讀要更保守：1b 本身「還是有洩漏」
#   合成資料當初是用「全部」真實資料（包含每一輪 1b 的測試 fold）內插出來的，
#   CSV 沒有記錄每筆合成資料是從哪幾筆真實資料做出來的，所以沒辦法把測試者的「影子」從訓練集拿掉。
#   - 1b 的分數因此偏樂觀，偏多少不知道（稀少類別的合成點幾乎是從少數幾個真人內插，可能偏很多），
#     它不是乾淨的估計，也不能當成「加合成資料最多能到多少」的可靠上限
#   - 能說的只有：就算有這個洩漏，1b 的 accuracy 仍沒有比猜多數高，看不出加合成資料對預測真人有幫助；
#     1b 的 macro recall 比階段 2 高，也可能是洩漏造成的，不能當成合成資料有用的證據
#   - 所以最終模型只用真實問卷訓練與評估
orig_pos = np.where(df["is_original"])[0]
syn_pos = np.where(~df["is_original"])[0]
cv_real_test = [(np.concatenate([orig_pos[tr], syn_pos]), orig_pos[te])
                for tr, te in cv_prog.split(orig[FEATURES], orig["NObeyesdad"])]

STAGES = [  # (名稱, 資料, 目標欄位, 類別加權, 交叉驗證方式)
    ("1: 7 classes, all data (incl. synthetic)",       df,   "NObeyesdad", None, cv_prog),
    ("1b: 7 classes, train +synthetic, test real only", df,  "NObeyesdad", None, cv_real_test),
    ("2: 7 classes, real data only",                   orig, "NObeyesdad", None, cv_prog),
    ("3: 4 classes (under/normal/over/obese)",         orig, "Group4",     None, cv_prog),
    ("4: 3 classes (normal-/over/obese)",              orig, "Group3",     None, cv_prog),
    ("5: 2 classes (BMI < 25 / BMI >= 25)",            orig, "BMI25",      None, cv_prog),
    ("6: 2 classes + class weights",                   orig, "BMI25",      "balanced", cv_prog),
]
rows = []
for name, d, target, cw, cv in STAGES:
    pipe = make_pipe(RandomForestClassifier(n_estimators=200, random_state=67, class_weight=cw))
    r = cross_validate(pipe, d[FEATURES], d[target], cv=cv, n_jobs=-1,
                       scoring=["accuracy", "f1_macro", "recall_macro"])
    ev = orig if name.startswith("1b") else d               # 1b 的基準用「真實資料」算
    counts = ev[target].value_counts()
    rows.append({"stage": name, "classes": len(counts), "smallest class n": int(counts.min()),
                 "baseline(guess majority)": counts.max() / len(ev),
                 "accuracy": r["test_accuracy"].mean(),
                 "F1(macro)": r["test_f1_macro"].mean(),
                 "recall(macro)": r["test_recall_macro"].mean()})
prog = pd.DataFrame(rows)
prog["accuracy - baseline"] = prog["accuracy"] - prog["baseline(guess majority)"]
print(prog.round(3).to_string(index=False))

# 調整過程圖：每個階段的 accuracy / F1 / recall，黑色橫線是「全部猜多數類別」的基準
fig, ax = plt.subplots(figsize=(14, 5.5))
x = np.arange(len(prog)); w = 0.26
ax.bar(x - w, prog["accuracy"], w, label="accuracy")
ax.bar(x, prog["F1(macro)"], w, label="F1 (macro)")
ax.bar(x + w, prog["recall(macro)"], w, label="recall (macro)")
for xi, b in zip(x, prog["baseline(guess majority)"]):
    ax.hlines(b, xi - 0.42, xi + 0.42, colors="black", linestyles="--", linewidth=1.5)
ax.plot([], [], "k--", label="baseline (always guess majority)")
ax.set_xticks(x)
ax.set_xticklabels(["1: 7 classes\nall data\n(with synthetic)", "1b: 7 classes\ntrain +synthetic\ntest real only\n(still leaky)",
                    "2: 7 classes\nreal data only",
                    "3: 4 classes\nunder/normal/\nover/obese", "4: 3 classes\nnormal-/over/\nobese",
                    "5: 2 classes\nBMI < 25 /\nBMI >= 25", "6: 2 classes\n+ class weights"], fontsize=9)
ax.set_ylim(0, 1); ax.set_title("From 7 classes to 2 classes: what changes at each step (5x repeated 3-fold CV)")
ax.legend(loc="upper right", ncol=2)
save("14_adjustment_progress")


# %% 6-2. 二分類：比較模型（只用 dev，測試集不碰）
# [修正2] 原本兩個模型都加 class_weight="balanced"，再用門檻 0.5 的 F1 挑模型。問題是：
#   - 加權會把「BMI ≥ 25」的機率整體往上推，介面上顯示的「機率」就不是真的機率
#   - F1 會隨門檻改變，用固定 0.5 的 F1 挑模型，等於把「加權」和「門檻」兩件事混在一起
#   現在改成：用不受門檻影響的指標挑模型：AUC（排序能力）＋ Brier score（機率準不準，越低越好），
#   以 Brier 為主（介面會把機率顯示給使用者看，所以機率要準）；門檻在 6-3 另外選
# [修正3] 原本 CANDS 四個模型（含加權版）都可以被選成最終模型，而且「CANDS 排越前面越簡單」的順序裡
#   LogReg (balanced) 排在 RandomForest 前面，一個標準誤內就可能意外選到加權版。現在分成兩份：
#   - CANDS：全部拿來比較、畫校正圖（加權版只當「機率被推高」的對照組）
#   - FINAL_CANDS：真的可以當最終模型的，只有不加權的版本，由簡單排到複雜
#     （類別不平衡改用 6-3 的門檻處理，所以加權版從一開始就不列入最終候選，不是看了結果才排除）

# [修正3] 用 classes_ 找出「BMI25 = 1」那一欄的機率，不假設它一定是第 2 欄
POS = 1                                              # BMI25 = 1 表示 BMI ≥ 25
def proba_pos(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(POS)]

def cv_proba_pos(model, X, y, cv):
    # cross_val_predict 回傳的欄位順序＝排序後的類別（和 fit 之後的 classes_ 一樣）
    P = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    return P[:, list(np.unique(y)).index(POS)]

# [修正3] 校正不能只看「平均預測機率」：平均對了，也可能高的估太高、低的估太低剛好抵銷
#   - 平均差（calibration-in-the-large）：平均預測機率 − 真實比例，越接近 0 越好
#   - 校正斜率（calibration slope）：用 logit(預測機率) 對真實答案做邏輯迴歸的斜率，
#     1 最好；< 1 表示機率太極端（高的太高、低的太低），> 1 表示機率太保守（都擠在中間）
#   - ECE：把預測機率分 5 組，每組「平均預測」和「實際比例」差多少，依人數加權平均，越小越好
#   再配合 6-3 的校正圖一起看
def calibration_slope(y, p, iters=50):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.column_stack([np.ones_like(z), z])
    b = np.zeros(2)                                  # 不加懲罰的邏輯迴歸（牛頓法），只有截距和斜率兩個參數
    for _ in range(iters):
        q = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - q))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b[1]

def calib_stats(y, p, n_bins=5):
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin")
    ece = (g.size() / len(p) * (g["p"].mean() - g["y"].mean()).abs()).sum()
    return {"mean p - actual": p.mean() - y.mean(), "calib slope": calibration_slope(y, p), "ECE": ece}

cv5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=67)
cv5_splits = list(cv5.split(dev[FEATURES], dev["BMI25"]))   # 所有模型用「同一組」25 次切分，才能成對比較
cv_one = StratifiedKFold(5, shuffle=True, random_state=67)
y_dev = dev["BMI25"].values
CANDS = {"LogReg": LogisticRegression(max_iter=1000),
         "LogReg (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
         "RandomForest": RandomForestClassifier(n_estimators=300, random_state=67, min_samples_leaf=5),
         "RandomForest (balanced)": RandomForestClassifier(n_estimators=300, random_state=67,
                                                           min_samples_leaf=5, class_weight="balanced")}
FINAL_CANDS = ["LogReg", "RandomForest"]             # [修正3] 只有這兩個可以當最終模型（簡單 → 複雜）
assert all(n in CANDS and "balanced" not in n for n in FINAL_CANDS)

rows, fold_brier, p_dev_cv = [], {}, {}
for name, m in CANDS.items():
    r = cross_validate(make_pipe(m), dev[FEATURES], y_dev, cv=cv5_splits, n_jobs=-1,
                       scoring={"roc_auc": "roc_auc", "brier": "neg_brier_score"})
    fold_brier[name] = -r["test_brier"]              # 每一次切分的 Brier（25 個）
    p_dev_cv[name] = cv_proba_pos(make_pipe(m), dev[FEATURES], y_dev, cv_one)
    rows.append({"model": name, "final candidate": name in FINAL_CANDS,
                 "AUC": r["test_roc_auc"].mean(), "Brier": fold_brier[name].mean(),
                 **calib_stats(y_dev, p_dev_cv[name])})
cmp = pd.DataFrame(rows).set_index("model")
print("dev 裡 BMI >= 25 的真實比例:", round(y_dev.mean(), 3))
print("Brier 基準（永遠猜真實比例）:", round(y_dev.mean() * (1 - y_dev.mean()), 3))
print("校正指標用 dev 的 5-fold 交叉驗證預測計算（mean p - actual 越接近 0、calib slope 越接近 1、ECE 越小越好）")
print(cmp.round(3).to_string())

# %% 6-3. 最終模型：one-standard-error 規則選模型，再在 dev 上選門檻
# [修正3] 原本的「Brier SE」＝各 fold Brier 的標準差 / √25，有兩個問題：
#   (1) 重複交叉驗證的 25 個分數彼此不獨立（訓練資料大量重疊），直接除以 √25 會把誤差算得太小
#   (2) 只看最好那個模型自己的 SE，沒有用到「兩個模型在同一份切分上的成對差異」
#   現在改成：在同一組 25 次切分上算「每個候選 − 最好模型」的 Brier 差，
#   標準誤用重複 k-fold 的修正公式（Nadeau & Bengio 的 corrected resampled t-test，Bouckaert & Frank 用在重複 k-fold）：
#     SE = sqrt( (1/J + n_test/n_train) × 差異的變異數 )，J = 25 次，5-fold 時 n_test/n_train = 1/4
#   規則：FINAL_CANDS 由簡單排到複雜，第一個「平均差 ≤ 1 個修正後 SE」的模型就是最終模型
J = len(cv5_splits)
ratio = len(cv5_splits[0][1]) / len(cv5_splits[0][0])          # n_test / n_train ≈ 1/4
best = min(FINAL_CANDS, key=lambda n: fold_brier[n].mean())
rows = []
for name in FINAL_CANDS:
    d = fold_brier[name] - fold_brier[best]
    se = np.sqrt((1 / J + ratio) * d.var(ddof=1)) if name != best else 0.0
    rows.append({"model": name, "Brier": fold_brier[name].mean(), "diff vs best": d.mean(),
                 "corrected SE of diff": se, "naive SE (old way)": fold_brier[best].std() / np.sqrt(J),
                 "within 1 SE": d.mean() <= se})
sel = pd.DataFrame(rows).set_index("model")
print(sel.round(4).to_string())
FINAL_NAME = sel.index[sel["within 1 SE"]][0]                 # 誤差範圍內最簡單的模型
assert FINAL_NAME in FINAL_CANDS and "balanced" not in FINAL_NAME
print("FINAL_CANDS 中 Brier 最低:", best, "→ 最終模型（1 個 SE 內最簡單）:", FINAL_NAME)
# [修正3] 規則只看 Brier；選出來之後再把校正指標印出來對照，介面顯示機率時要知道它的弱點
print("最終模型的校正（dev CV）:", {k: round(float(cmp.loc[FINAL_NAME, k]), 3) for k in ["mean p - actual", "calib slope", "ECE"]},
      "；Brier 最低的", best, ":", {k: round(float(cmp.loc[best, k]), 3) for k in ["mean p - actual", "calib slope", "ECE"]})
proba_dev = p_dev_cv[FINAL_NAME]

# [修正2] 機率校正檢查（calibration curve）：把預測機率分 5 組，看每組實際 BMI ≥ 25 的比例
#   點落在對角線上＝「說 40% 的人，真的約 40% 是 BMI ≥ 25」
#   [修正3] 圖例另外標校正斜率，和 6-2 表格的平均差、ECE 一起看
fig, ax = plt.subplots(figsize=(7.5, 6))
for name in CANDS:
    p_ = p_dev_cv[name]
    fy, fx = calibration_curve(y_dev, p_, n_bins=5, strategy="quantile")
    ax.plot(fx, fy, "o-", label=f"{name} (Brier {brier_score_loss(y_dev, p_):.3f}, "
                                f"slope {cmp.loc[name, 'calib slope']:.2f})")
ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("predicted probability of BMI >= 25"); ax.set_ylabel("actual share with BMI >= 25")
ax.set_title("Calibration on dev set (5-fold CV predictions)"); ax.legend(fontsize=8)
save("18_calibration_dev")

# [修正2] 門檻在 dev 的交叉驗證預測上選（F1 最高的那個），選好就固定，不再看測試集調整
#   為什麼不是 0.5？BMI ≥ 25 只佔 36%，機率準確時大部分人的機率都在 0.5 以下，
#   用 0.5 會漏掉很多 BMI ≥ 25 的人；改用較低的門檻，取代原本的「類別加權」
ths = np.round(np.arange(0.20, 0.71, 0.01), 2)
pr = [precision_score(y_dev, proba_dev >= t, zero_division=0) for t in ths]
rc = [recall_score(y_dev, proba_dev >= t) for t in ths]
f1s = [f1_score(y_dev, proba_dev >= t, zero_division=0) for t in ths]
THRESHOLD = float(ths[int(np.argmax(f1s))])
print("dev 上 F1 最高的門檻:", THRESHOLD, " F1 = %.3f" % max(f1s))
plt.figure(figsize=(8, 5))
plt.plot(ths, pr, label="precision"); plt.plot(ths, rc, label="recall"); plt.plot(ths, f1s, label="F1")
plt.axvline(0.5, color="gray", linestyle=":", label="0.5")
plt.axvline(THRESHOLD, color="red", linestyle="--", label=f"chosen = {THRESHOLD:.2f}")
plt.xlabel("threshold"); plt.title(f"Precision / recall / F1 vs threshold ({FINAL_NAME}, dev set, 5-fold CV)")
plt.legend()
save("16_threshold_tradeoff")

# %% 6-4. 保留測試集：只在這裡用一次
# [修正2] 用 dev 全部訓練 → 對沒看過的 test 預測 → 用 6-3 選好的門檻算分數
# [修正3] 這裡的成績屬於「只用 dev（366 筆）訓練的模型」dev_model，不是之後存檔的部署模型；
#   而且 test 曾參與第 2、5、6 步定題目的探索（見第 3 步的說明），只對選模型／選門檻是獨立的
dev_model = make_pipe(CANDS[FINAL_NAME]).fit(dev[FEATURES], y_dev)
y_test = test["BMI25"].values
proba_test = proba_pos(dev_model, test[FEATURES])
pred_test = (proba_test >= THRESHOLD).astype(int)

def summary(y, p, t):
    yhat = (p >= t).astype(int)
    return {"AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "F1": f1_score(y, yhat, zero_division=0)}
res = pd.DataFrame({f"dev CV (threshold {THRESHOLD:.2f})": summary(y_dev, proba_dev, THRESHOLD),
                    f"TEST, dev-trained model (threshold {THRESHOLD:.2f})": summary(y_test, proba_test, THRESHOLD),
                    "TEST, dev-trained model (threshold 0.50)": summary(y_test, proba_test, 0.5)}).T
print("測試集 baseline（永遠猜 BMI < 25）accuracy:", round((y_test == 0).mean(), 3))
print(res.round(3).to_string())
print("測試集校正（dev 訓練的模型）:", {k: round(float(v), 3) for k, v in calib_stats(y_test, proba_test).items()})

# 測試集只有 122 人，分數本身會晃：用 bootstrap（重抽 2000 次）估 95% 信賴區間
rng = np.random.default_rng(67)
boot = {"AUC": [], "F1": [], "recall": [], "precision": []}
for _ in range(2000):
    i = rng.integers(0, len(y_test), len(y_test))
    if y_test[i].min() == y_test[i].max():
        continue
    s_ = summary(y_test[i], proba_test[i], THRESHOLD)
    for k in boot:
        boot[k].append(s_[k])
for k, v in boot.items():
    print(f"測試集 {k}（dev 訓練的模型）: {res.iloc[1][k]:.3f}  "
          f"95% CI [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]")

fpr, tpr, _ = roc_curve(y_test, proba_test, pos_label=POS)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba_test):.3f}")
axes[0].plot([0, 1], [0, 1], "k--", label="random guess")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate (recall)")
axes[0].set_title(f"ROC on held-out test: {FINAL_NAME} trained on dev only", fontsize=10); axes[0].legend()
cm2 = pd.DataFrame(confusion_matrix(y_test, pred_test, labels=[0, 1]), index=[f"True {l}" for l in LABELS2],
                   columns=[f"Predict {l}" for l in LABELS2])
print(cm2)
print(classification_report(y_test, pred_test, labels=[0, 1], target_names=LABELS2, zero_division=0))
sns.heatmap(cm2, annot=True, fmt="d", cmap="Blues", ax=axes[1])
axes[1].set_title(f"Confusion matrix (test set, n={len(y_test)}, threshold = {THRESHOLD:.2f})", fontsize=10)
save("15_roc_and_confusion_binary")

# 部署模型：用全部真實資料（dev + test，488 筆）重新訓練，給介面使用；模型種類和門檻都是在 dev 上決定的
# [修正3] 部署模型 deploy_model 和上面的 dev_model 是兩個不同的模型：
#   - 上面的 test 成績是 dev_model 的，部署模型沒有另外的資料可以測，所以沒有自己的 test 成績
#   - 多了 122 筆訓練資料，部署模型通常不會比 dev_model 差，但這是預期，沒有被量測過
#   - 門檻 THRESHOLD 是用 dev 交叉驗證的機率選的，直接沿用到部署模型
deploy_model = make_pipe(CANDS[FINAL_NAME]).fit(orig[FEATURES], orig["BMI25"])
print(f"部署模型：{FINAL_NAME}，用全部 {len(orig)} 筆真實資料重新訓練；"
      f"上面的測試成績是只用 dev {len(dev)} 筆訓練的模型，不是部署模型本身的成績")
feat_names = deploy_model.named_steps["pre"].get_feature_names_out()
clf = deploy_model.named_steps["clf"]
# [修正] FINAL_NAME 改成自動選之後，可能是 LogReg 也可能是 RandomForest，兩種都要能畫
if hasattr(clf, "coef_"):
    # 邏輯迴歸的係數：哪些習慣和「BMI ≥ 25」一起出現（正）或比較少一起出現（負）；是相關，不是因果
    # [修正3] 二分類的 coef_ 是「classes_[1] 那一類」的係數，確認那一類就是 BMI25 = 1
    assert list(clf.classes_).index(POS) == 1
    coef = pd.Series(clf.coef_[0], index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    coef.plot(kind="barh", title="Deployed Logistic Regression coefficients (positive = more likely BMI >= 25)")
else:
    imp_final = pd.Series(clf.feature_importances_, index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    imp_final.plot(kind="barh", title=f"Feature importance: deployed {FINAL_NAME} (refit on all real data)")
save("17_final_model_features")

# ======================================================================
# %% 7. 存檔給介面使用（二分類：BMI 是否 ≥ 25）
# ======================================================================
# Pipeline 內含編碼與標準化，介面端直接丟原始欄位即可
# 檔名維持 Obesity-Risk.pkl，介面不用改載入的路徑
# [修正3] 存的是部署模型 deploy_model；BMI ≥ 25 的機率要用 classes_ 找欄位（proba_pos），不要寫死第 2 欄
# [修正2] 門檻另存成 Obesity-Risk_threshold.json，介面的 THRESHOLD 要改成這個值（不再是 0.5）
joblib.dump(deploy_model, "Obesity-Risk.pkl")
with open("Obesity-Risk_threshold.json", "w", encoding="utf-8") as f:
    json.dump({"model": FINAL_NAME, "threshold": THRESHOLD, "positive_class": POS,
               "label_1": "BMI >= 25 (overweight or obese)", "label_0": "BMI < 25",
               "deployed_model": f"refit on all {len(orig)} real rows (dev + test)",
               "test_metrics_from": f"same settings trained on dev only ({len(dev)} rows), "
                                    f"evaluated once on test ({len(test)} rows)",
               "threshold_from": "max F1 on dev 5-fold CV predictions"}, f, ensure_ascii=False, indent=1)
print("已存檔 Obesity-Risk.pkl（部署模型", FINAL_NAME, "）與 Obesity-Risk_threshold.json（門檻", THRESHOLD, "）")
print("輸入欄位（名稱需一致）:", FEATURES)

model = joblib.load("Obesity-Risk.pkl")
sample = orig[FEATURES].iloc[[0]]
p1 = proba_pos(model, sample)[0]              # 屬於「BMI ≥ 25（BMI25 = 1）」的機率，用 classes_ 找欄位
print(f"BMI ≥ 25 的機率: {p1:.2f} → {'偏向 BMI ≥ 25' if p1 >= THRESHOLD else '偏向 BMI < 25'}（門檻 {THRESHOLD:.2f}）")
