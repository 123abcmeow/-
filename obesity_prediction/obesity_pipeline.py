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
#   注意：第 5、6 步的探索（決定改成二分類）有看過全部 488 筆，那是「定題目」，不是調模型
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
#   (3) 專題最後只需要知道「這餐適不適合我」＝有沒有過重/肥胖風險
# 所以一步一步把問題簡化，並且每一步都用同一種評估方式（重複交叉驗證）比較。
# （Group3 / BMI25 欄位已在第 2 步建立，orig 也已包含它們）
cv_prog = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=67)
 
# [修正2] 加一個 1b：訓練時放合成資料，但「只用真實問卷測試」
#   階段 1 的測試 fold 裡大多是合成資料，合成資料是由真實資料內插出來的，和訓練集裡的點非常像（跨 fold 洩漏），
#   所以 0.85 不代表模型對真人有用。1b 把合成資料只放在訓練那一邊，測試只看真實問卷。
#   （合成資料當初是用「全部」真實資料做出來的，裡面還是有測試者的影子，所以 1b 仍可能稍微偏高，只能當上限看）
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
ax.set_xticklabels(["1: 7 classes\nall data\n(with synthetic)", "1b: 7 classes\ntrain +synthetic\ntest real only",
                    "2: 7 classes\nreal data only",
                    "3: 4 classes\nunder/normal/\nover/obese", "4: 3 classes\nnormal-/over/\nobese",
                    "5: 2 classes\nBMI < 25 /\nBMI >= 25", "6: 2 classes\n+ class weights"], fontsize=9)
ax.set_ylim(0, 1); ax.set_title("From 7 classes to 2 classes: what changes at each step (5x repeated 3-fold CV)")
ax.legend(loc="upper right", ncol=2)
save("14_adjustment_progress")
 
# %% 6-2. 二分類：比較模型（只用 dev，測試集不碰）
# [修正2] 原本兩個模型都加 class_weight="balanced"，再用門檻 0.5 的 F1 挑模型。問題是：
#   - 加權會把「BMI ≥ 25」的機率整體往上推（平均預測機率約 0.47，但真實比例只有 0.36），
#     介面上顯示的「機率」就不是真的機率
#   - F1 會隨門檻改變，用固定 0.5 的 F1 挑模型，等於把「加權」和「門檻」兩件事混在一起
#   現在改成：
#   - 比較有/沒有加權的版本，用不受門檻影響的指標挑模型：
#     AUC（排序能力）＋ Brier score（機率準不準，越低越好）
#   - 以 Brier 為主（介面會把機率顯示給使用者看，所以機率要準）；差距在誤差範圍內（1 個標準誤）
#     就選比較簡單、能解釋方向的 LogReg（CANDS 排越前面越簡單）；門檻在 6-3 另外選
cv5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=67)
CANDS = {"LogReg": LogisticRegression(max_iter=1000),
         "LogReg (balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
         "RandomForest": RandomForestClassifier(n_estimators=300, random_state=67, min_samples_leaf=5),
         "RandomForest (balanced)": RandomForestClassifier(n_estimators=300, random_state=67,
                                                           min_samples_leaf=5, class_weight="balanced")}
rows = []
for name, m in CANDS.items():
    r = cross_validate(make_pipe(m), dev[FEATURES], dev["BMI25"], cv=cv5, n_jobs=-1,
                       scoring={"roc_auc": "roc_auc", "brier": "neg_brier_score"})
    p_cv = cross_val_predict(make_pipe(m), dev[FEATURES], dev["BMI25"],
                             cv=StratifiedKFold(5, shuffle=True, random_state=67), method="predict_proba")[:, 1]
    rows.append({"model": name, "AUC": r["test_roc_auc"].mean(), "Brier": -r["test_brier"].mean(),
                 "Brier SE": r["test_brier"].std() / np.sqrt(len(r["test_brier"])),
                 "mean predicted p": p_cv.mean()})
cmp = pd.DataFrame(rows).set_index("model")
print("dev 裡 BMI >= 25 的真實比例:", round(dev["BMI25"].mean(), 3),
      "（mean predicted p 越接近這個值，機率越沒有被推高或壓低）")
print("Brier 基準（永遠猜真實比例）:", round(dev["BMI25"].mean() * (1 - dev["BMI25"].mean()), 3))
print(cmp.round(3).to_string())
 
# %% 6-3. 最終模型：在 dev 上檢查機率、選門檻
best = cmp["Brier"].idxmin()
ok = cmp.index[cmp["Brier"] <= cmp.loc[best, "Brier"] + cmp.loc[best, "Brier SE"]]
FINAL_NAME = ok[0]                                   # 誤差範圍內最簡單的模型
print("Brier 最低:", best, "；誤差範圍內的模型:", list(ok), "→ 最終模型:", FINAL_NAME)
final_pipe = make_pipe(CANDS[FINAL_NAME])
cv_one = StratifiedKFold(5, shuffle=True, random_state=67)
y_dev = dev["BMI25"].values
proba_dev = cross_val_predict(final_pipe, dev[FEATURES], y_dev, cv=cv_one, method="predict_proba")[:, 1]
 
# [修正2] 機率校正檢查（calibration curve）：把預測機率分 5 組，看每組實際 BMI ≥ 25 的比例
#   點落在對角線上＝「說 40% 的人，真的約 40% 是 BMI ≥ 25」
#   加權版的點會整排落在對角線右下方（機率被推高），所以這裡不用加權
fig, ax = plt.subplots(figsize=(7.5, 6))
for name in CANDS:
    p_ = proba_dev if name == FINAL_NAME else cross_val_predict(
        make_pipe(CANDS[name]), dev[FEATURES], y_dev, cv=cv_one, method="predict_proba")[:, 1]
    fy, fx = calibration_curve(y_dev, p_, n_bins=5, strategy="quantile")
    ax.plot(fx, fy, "o-", label=f"{name} (Brier {brier_score_loss(y_dev, p_):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("predicted probability of BMI >= 25"); ax.set_ylabel("actual share with BMI >= 25")
ax.set_title("Calibration on dev set (5-fold CV predictions)"); ax.legend()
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
plt.xlabel("threshold"); plt.title("Precision / recall / F1 vs threshold (dev set, 5-fold CV)"); plt.legend()
save("16_threshold_tradeoff")
 
# %% 6-4. 獨立測試集：只在這裡用一次
# [修正2] 用 dev 全部訓練 → 對沒看過的 test 預測 → 用 6-3 選好的門檻算分數
final_pipe.fit(dev[FEATURES], y_dev)
y_test = test["BMI25"].values
proba_test = final_pipe.predict_proba(test[FEATURES])[:, 1]
pred_test = (proba_test >= THRESHOLD).astype(int)
 
def summary(y, p, t):
    yhat = (p >= t).astype(int)
    return {"AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p), "accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "F1": f1_score(y, yhat, zero_division=0)}
res = pd.DataFrame({f"dev CV (threshold {THRESHOLD:.2f})": summary(y_dev, proba_dev, THRESHOLD),
                    f"TEST (threshold {THRESHOLD:.2f})": summary(y_test, proba_test, THRESHOLD),
                    "TEST (threshold 0.50)": summary(y_test, proba_test, 0.5)}).T
print("測試集 baseline（永遠猜 BMI < 25）accuracy:", round((y_test == 0).mean(), 3))
print(res.round(3).to_string())
 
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
    print(f"測試集 {k}: {res.iloc[1][k]:.3f}  95% CI [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]")
 
fpr, tpr, _ = roc_curve(y_test, proba_test)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba_test):.3f}")
axes[0].plot([0, 1], [0, 1], "k--", label="random guess")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate (recall)")
axes[0].set_title(f"ROC curve on held-out test set: {FINAL_NAME}"); axes[0].legend()
cm2 = pd.DataFrame(confusion_matrix(y_test, pred_test), index=[f"True {l}" for l in LABELS2],
                   columns=[f"Predict {l}" for l in LABELS2])
print(cm2)
print(classification_report(y_test, pred_test, target_names=LABELS2, zero_division=0))
sns.heatmap(cm2, annot=True, fmt="d", cmap="Blues", ax=axes[1])
axes[1].set_title(f"Confusion matrix (test set, n={len(y_test)}, threshold = {THRESHOLD:.2f})")
save("15_roc_and_confusion_binary")
 
# 用全部真實資料（dev + test）重新訓練最終模型，給介面使用；設定（模型、門檻）都是在 dev 上決定的
final_pipe.fit(orig[FEATURES], orig["BMI25"])
feat_names = final_pipe.named_steps["pre"].get_feature_names_out()
clf = final_pipe.named_steps["clf"]
# [修正] FINAL_NAME 改成自動選之後，可能是 LogReg 也可能是 RandomForest，兩種都要能畫
if hasattr(clf, "coef_"):
    # 邏輯迴歸的係數：哪些習慣和「BMI ≥ 25」一起出現（正）或比較少一起出現（負）；是相關，不是因果
    coef = pd.Series(clf.coef_[0], index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    coef.plot(kind="barh", title="Logistic Regression coefficients (positive = more likely BMI >= 25)")
else:
    imp_final = pd.Series(clf.feature_importances_, index=feat_names).sort_values()
    plt.figure(figsize=(9, 8))
    imp_final.plot(kind="barh", title=f"Feature importance: {FINAL_NAME}")
save("17_final_model_features")
 
# ======================================================================
# %% 7. 存檔給介面使用（二分類：BMI 是否 ≥ 25）
# ======================================================================
# Pipeline 內含編碼與標準化，介面端直接丟原始欄位即可
# 檔名維持 Obesity-Risk.pkl，介面不用改載入的路徑；predict_proba 的第 2 欄＝BMI ≥ 25 的機率
# [修正2] 門檻另存成 Obesity-Risk_threshold.json，介面的 THRESHOLD 要改成這個值（不再是 0.5）
joblib.dump(final_pipe, "Obesity-Risk.pkl")
with open("Obesity-Risk_threshold.json", "w", encoding="utf-8") as f:
    json.dump({"model": FINAL_NAME, "threshold": THRESHOLD,
               "label_1": "BMI >= 25 (overweight or obese)", "label_0": "BMI < 25"}, f, ensure_ascii=False)
print("已存檔 Obesity-Risk.pkl（", FINAL_NAME, "）與 Obesity-Risk_threshold.json（門檻", THRESHOLD, "）")
print("輸入欄位（名稱需一致）:", FEATURES)
 
model = joblib.load("Obesity-Risk.pkl")
sample = orig[FEATURES].iloc[[0]]
p1 = model.predict_proba(sample)[0, 1]        # 屬於「BMI ≥ 25(1)」的機率
print(f"BMI ≥ 25 的機率: {p1:.2f} → {'偏向 BMI ≥ 25' if p1 >= THRESHOLD else '偏向 BMI < 25'}（門檻 {THRESHOLD:.2f}）")
 