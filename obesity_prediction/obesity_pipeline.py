# 肥胖等級預測：流程照老師的五個步驟，畫圖和訓練合在同一份
#   1 取得資料 → 2 資料清理 → 3 資料切割 → 4 模型選擇與使用 → 5 結果分析與驗證
# VS Code：點每個 "# %%" 上方的 Run Cell，或整份執行 python obesity_pipeline.py
# 需要套件：pandas numpy scikit-learn matplotlib seaborn joblib
# 所有圖存到 figures/，最後的二分類模型存成 Obesity-Risk.pkl
# （這一份取代之前的 obesity_model.py 與 obesity_eda.py）
#
# 修正版：標 [修正] 的地方是這次改過的，原因寫在旁邊

# %% 0. import modules
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     cross_validate, cross_val_predict, validation_curve, learning_curve)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, recall_score, precision_score,
                             f1_score, classification_report, log_loss, roc_curve, roc_auc_score)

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
print("前 498 筆全部是整數、身高 2 位小數:", bool(is_int[:RAW_N].all() and h_2dp[:RAW_N].all()))
print("第 499 筆起第一筆就不是整數:", not bool(is_int[RAW_N]))
print("498 筆之後剛好落在整數上的合成資料:", int(is_int[RAW_N:].sum()), "筆（內插兩個相同的點，不是原始資料）")
assert is_int[:RAW_N].all() and not is_int[RAW_N], "原始/合成的分界不是第 498 筆，請檢查 CSV 版本"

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
#   原始問卷裡 10 筆（同一份問卷重複送出）、合成資料裡 14 筆（SMOTE 在相同的點之間內插）
#   不刪的話，同一筆可能同時出現在訓練集和測試集，分數會偏高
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
df["Risk"] = df["Group4"].isin(["Overweight", "Obese"]).astype(int)   # 1 = 過重或肥胖（有風險）

# [修正] 所有衍生欄位都建好之後才切出 orig，之後不會再出現「舊的 orig 沒有 Risk 欄位」的問題
orig = df[df["is_original"]]
DATASETS = {"original": orig, "all": df}

print(df["NObeyesdad"].value_counts())
print("清理後 原始:", len(orig), "合成:", len(df) - len(orig), "合計:", len(df))

# 移除模型不用的欄位：Height / Weight（等級本來就是用它們算的，放進去等於洩漏答案）
# 其餘輔助欄位（is_original, Group4, Group3, Risk, Level, BMI）只拿來畫圖與評估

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
#   (3) 專題最後只需要知道「這餐適不適合我」＝有沒有過重/肥胖風險
# 所以一步一步把問題簡化，並且每一步都用同一種評估方式（重複交叉驗證）比較。
# （Group3 / Risk 欄位已在第 2 步建立，orig 也已包含它們）
cv_prog = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=67)

STAGES = [  # (名稱, 資料, 目標欄位, 類別加權)
    ("1: 7 classes, all data (incl. synthetic)", df,   "NObeyesdad", None),
    ("2: 7 classes, real data only",             orig, "NObeyesdad", None),
    ("3: 4 classes (under/normal/over/obese)",   orig, "Group4",     None),
    ("4: 3 classes (normal-/over/obese)",        orig, "Group3",     None),
    ("5: 2 classes (not at risk / at risk)",     orig, "Risk",       None),
    ("6: 2 classes + class weights",             orig, "Risk",       "balanced"),
]
rows = []
for name, d, target, cw in STAGES:
    pipe = make_pipe(RandomForestClassifier(n_estimators=200, random_state=67, class_weight=cw))
    r = cross_validate(pipe, d[FEATURES], d[target], cv=cv_prog, n_jobs=-1,
                       scoring=["accuracy", "f1_macro", "recall_macro"])
    counts = d[target].value_counts()
    rows.append({"stage": name, "classes": len(counts), "smallest class n": int(counts.min()),
                 "baseline(guess majority)": counts.max() / len(d),
                 "accuracy": r["test_accuracy"].mean(),
                 "F1(macro)": r["test_f1_macro"].mean(),
                 "recall(macro)": r["test_recall_macro"].mean()})
prog = pd.DataFrame(rows)
prog["accuracy - baseline"] = prog["accuracy"] - prog["baseline(guess majority)"]
print(prog.round(3).to_string(index=False))

# 調整過程圖：每個階段的 accuracy / F1 / recall，黑色橫線是「全部猜多數類別」的基準
fig, ax = plt.subplots(figsize=(13, 5.5))
x = np.arange(len(prog)); w = 0.26
ax.bar(x - w, prog["accuracy"], w, label="accuracy")
ax.bar(x, prog["F1(macro)"], w, label="F1 (macro)")
ax.bar(x + w, prog["recall(macro)"], w, label="recall (macro)")
for xi, b in zip(x, prog["baseline(guess majority)"]):
    ax.hlines(b, xi - 0.42, xi + 0.42, colors="black", linestyles="--", linewidth=1.5)
ax.plot([], [], "k--", label="baseline (always guess majority)")
ax.set_xticks(x)
ax.set_xticklabels(["1: 7 classes\nall data\n(with synthetic)", "2: 7 classes\nreal data only",
                    "3: 4 classes\nunder/normal/\nover/obese", "4: 3 classes\nnormal-/over/\nobese",
                    "5: 2 classes\nnot at risk /\nat risk", "6: 2 classes\n+ class weights"], fontsize=9)
ax.set_ylim(0, 1); ax.set_title("From 7 classes to 2 classes: what changes at each step (5x repeated 3-fold CV)")
ax.legend(loc="upper right", ncol=2)
save("14_adjustment_progress")

# %% 6-2. 二分類：比較兩個模型（Logistic Regression 與 Random Forest，皆加類別加權）
cv5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=67)
CANDS = {"LogReg (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
         "RandomForest (balanced)": RandomForestClassifier(n_estimators=300, random_state=67,
                                                           class_weight="balanced")}
rows = []
for name, m in CANDS.items():
    r = cross_validate(make_pipe(m), orig[FEATURES], orig["Risk"], cv=cv5, n_jobs=-1,
                       scoring=["accuracy", "roc_auc", "f1", "recall", "precision"])
    rows.append({"model": name, **{k.replace("test_", ""): v.mean() for k, v in r.items()
                                   if k.startswith("test_")}})
cmp = pd.DataFrame(rows).set_index("model")
print("baseline(always guess 'not at risk'):", round((orig["Risk"] == 0).mean(), 3))
print(cmp.round(3).to_string())

# %% 6-3. 最終模型：ROC 曲線、混淆矩陣、門檻（threshold）調整
# [修正] 原本 FINAL_NAME 寫死成 LogReg，是在看到上面的表之前就決定的
#        現在改成「上表 F1 最高的模型」自動選（F1 同時兼顧抓得到風險者與不誤判）
FINAL_NAME = cmp["f1"].idxmax()
print("最終模型（F1 最高）:", FINAL_NAME)
final_pipe = make_pipe(CANDS[FINAL_NAME])
cv_one = StratifiedKFold(5, shuffle=True, random_state=67)
proba = cross_val_predict(final_pipe, orig[FEATURES], orig["Risk"], cv=cv_one, method="predict_proba")[:, 1]
y_true = orig["Risk"].values

fpr, tpr, _ = roc_curve(y_true, proba)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, proba):.3f}")
axes[0].plot([0, 1], [0, 1], "k--", label="random guess")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate (recall)")
axes[0].set_title(f"ROC curve: {FINAL_NAME}"); axes[0].legend()
pred05 = (proba >= 0.5).astype(int)
cm2 = pd.DataFrame(confusion_matrix(y_true, pred05), index=["True not at risk", "True at risk"],
                   columns=["Predict not at risk", "Predict at risk"])
print(cm2)
print(classification_report(y_true, pred05, target_names=["not at risk", "at risk"]))
sns.heatmap(cm2, annot=True, fmt="d", cmap="Blues", ax=axes[1])
axes[1].set_title("Confusion matrix (threshold = 0.5, 5-fold CV predictions)")
save("15_roc_and_confusion_binary")

# 門檻調整：機率超過多少才判斷為「有風險」？門檻低 → 抓到更多風險者(recall 高)但誤判也多(precision 低)
# [修正] 補充說明：
#   - 用了 class_weight="balanced"，模型會把「有風險」的機率往上推，所以 0.5 不一定是最合適的門檻
#   - 這張圖和上面的混淆矩陣用的是同一組交叉驗證預測，只適合「觀察」取捨；
#     如果要真的「選」一個門檻，應該另外留一份驗證資料來選，避免挑到剛好對這批資料最好的值
#   - zero_division=0：門檻很高時可能一筆都不預測為有風險，避免 precision 除以 0 的警告
ths = np.linspace(0.2, 0.8, 25)
pr = [precision_score(y_true, proba >= t, zero_division=0) for t in ths]
rc = [recall_score(y_true, proba >= t) for t in ths]
f1s = [f1_score(y_true, proba >= t) for t in ths]
plt.figure(figsize=(8, 5))
plt.plot(ths, pr, label="precision"); plt.plot(ths, rc, label="recall"); plt.plot(ths, f1s, label="F1")
plt.axvline(0.5, color="gray", linestyle=":")
plt.xlabel("threshold"); plt.title("Precision / recall / F1 vs threshold"); plt.legend()
save("16_threshold_tradeoff")

# 用全部真實資料訓練最終模型，畫出每個欄位的影響
final_pipe.fit(orig[FEATURES], orig["Risk"])
feat_names = final_pipe.named_steps["pre"].get_feature_names_out()
clf = final_pipe.named_steps["clf"]
# [修正] FINAL_NAME 改成自動選之後，可能是 LogReg 也可能是 RandomForest，兩種都要能畫
if hasattr(clf, "coef_"):
    # 邏輯迴歸的係數：哪些習慣讓「有風險」的機率上升（正）或下降（負）
    coef = pd.Series(clf.coef_[0], index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    coef.plot(kind="barh", title="Logistic Regression coefficients (positive = higher risk)")
else:
    imp_final = pd.Series(clf.feature_importances_, index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    imp_final.plot(kind="barh", title=f"Feature importance: {FINAL_NAME}")
save("17_final_model_features")

# ======================================================================
# %% 7. 存檔給介面使用（二分類：有沒有過重/肥胖風險）
# ======================================================================
# 用全部真實資料訓練；Pipeline 內含編碼與標準化，介面端直接丟原始欄位即可
joblib.dump(final_pipe, "Obesity-Risk.pkl")
print("已存檔 Obesity-Risk.pkl（", FINAL_NAME, "）")
print("輸入欄位（名稱需一致）:", FEATURES)

model = joblib.load("Obesity-Risk.pkl")
sample = orig[FEATURES].iloc[[0]]
p_risk = model.predict_proba(sample)[0, 1]        # 屬於「有風險(1)」的機率
print(f"過重或肥胖風險機率: {p_risk:.2f} → {'有風險' if p_risk >= 0.5 else '無風險'}（門檻 0.5）")
