"""Phần B - Tìm hiểu Scikit-learn: ví dụ minh họa quy trình học máy có giám sát.

Bài toán: phân loại khối u vú lành tính / ác tính trên bộ dữ liệu Breast Cancer Wisconsin
(có sẵn trong scikit-learn, không cần tải thêm).

Các bước: nạp dữ liệu -> chia train/test -> Pipeline (chuẩn hóa + mô hình)
-> so sánh 5 mô hình bằng cross-validation -> GridSearchCV tinh chỉnh siêu tham số
-> đánh giá trên tập test -> lưu mô hình.

Chạy:  python sklearn_demo.py
Kết quả: các hình fig1.png ... fig6.png trong thư mục fig/ và mô hình model.joblib.
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, roc_curve,  # noqa: E402
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score,  # noqa: E402
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

SEED = 42
OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     # Times New Roman; nếu máy không có thì dùng Liberation Serif (cùng kích thước chữ)
                     "font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
CLASS_VI = {0: "Ác tính", 1: "Lành tính"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- 1. Nạp và khám phá dữ liệu
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target                      # X: DataFrame 569 x 30, y: 0 = ác tính, 1 = lành tính
print(f"scikit-learn {sklearn.__version__} | X = {X.shape} | "
      f"ác tính = {(y == 0).sum()}, lành tính = {(y == 1).sum()} | thiếu = {int(X.isna().sum().sum())}")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
counts = y.map(CLASS_VI).value_counts()[["Lành tính", "Ác tính"]]
axes[0].bar(counts.index, counts.values, color=["#4C78A8", "#E45756"])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 5, str(v), ha="center")
axes[0].set_title("Số mẫu theo lớp")
for ax, col in zip(axes[1:], ["mean radius", "mean area"]):
    for cls, color in ((1, "#4C78A8"), (0, "#E45756")):
        ax.hist(X.loc[y == cls, col], bins=25, alpha=0.6, color=color, label=CLASS_VI[cls])
    ax.set_title(f"Phân bố '{col}'")
    ax.legend()
save(fig, "fig1.png")

# ---------------------------------------------------------------- 2. Chia train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"train = {len(X_train)}, test = {len(X_test)}")

# ---------------------------------------------------------------- 3. Vai trò của chuẩn hóa
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
knn_raw = cross_val_score(KNeighborsClassifier(), X_train, y_train, cv=cv).mean()
knn_scaled = cross_val_score(Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
                             X_train, y_train, cv=cv).mean()
print(f"KNN không chuẩn hóa = {knn_raw:.4f} | KNN có StandardScaler = {knn_scaled:.4f}")
print(f"Thang đo: 'mean area' trong [{X['mean area'].min():.0f}, {X['mean area'].max():.0f}], "
      f"'mean smoothness' trong [{X['mean smoothness'].min():.3f}, {X['mean smoothness'].max():.3f}]")

# ---------------------------------------------------------------- 4. So sánh 5 mô hình bằng CV
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "KNN (k=5)": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "SVM (RBF)": SVC(),
}
cv_scores = {}
for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
    cv_scores[name] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"CV {name:20s}: {cv_scores[name].mean():.4f} ± {cv_scores[name].std():.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
names = list(cv_scores)
means = [cv_scores[n].mean() for n in names]
stds = [cv_scores[n].std() for n in names]
ax.barh(names, means, xerr=stds, color="#4C78A8", capsize=4)
for i, m in enumerate(means):
    ax.text(1.003, i, f"{m:.3f}", va="center")
ax.set_xlim(0.85, 1.025)
ax.invert_yaxis()
ax.set_xlabel("Accuracy trung bình 5-fold (± độ lệch chuẩn)")
ax.set_title("So sánh mô hình bằng cross-validation trên tập train")
save(fig, "fig2.png")

# ---------------------------------------------------------------- 5. GridSearchCV cho SVM
pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(random_state=SEED))])
param_grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": [0.001, 0.01, 0.1, 1]}
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)
print(f"GridSearch: tốt nhất {grid.best_params_} | F1-macro CV = {grid.best_score_:.4f}")

res = pd.DataFrame(grid.cv_results_)
heat = res.pivot(index="param_clf__C", columns="param_clf__gamma", values="mean_test_score")
fig, ax = plt.subplots(figsize=(5.6, 4.2))
im = ax.imshow(heat.values, cmap="Blues", vmin=heat.values.min(), vmax=1)
ax.set_xticks(range(len(heat.columns)), [str(c) for c in heat.columns])
ax.set_yticks(range(len(heat.index)), [str(c) for c in heat.index])
ax.set_xlabel("gamma")
ax.set_ylabel("C")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.95 else "black")
ax.set_title("F1-macro (CV) theo C và gamma của SVM")
fig.colorbar(im, ax=ax)
save(fig, "fig3.png")

# ---------------------------------------------------------------- 6. Đánh giá trên tập test
best = grid.best_estimator_
y_pred = best.predict(X_test)
y_score = -best.decision_function(X_test)        # điểm càng lớn càng nghiêng về lớp ác tính (nhãn 0)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision_ac_tinh": precision_score(y_test, y_pred, pos_label=0),
    "recall_ac_tinh": recall_score(y_test, y_pred, pos_label=0),
    "f1_ac_tinh": f1_score(y_test, y_pred, pos_label=0),
    "roc_auc": roc_auc_score((y_test == 0).astype(int), y_score),
}
print("TEST:", " | ".join(f"{k} = {v:.4f}" for k, v in metrics.items()))
print("Ma trận nhầm lẫn [hàng = thực tế (ác, lành), cột = dự đoán]:", cm.tolist())
print(classification_report(y_test, y_pred, target_names=["ác tính", "lành tính"], digits=4))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(cm, display_labels=["Ác tính", "Lành tính"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_xlabel("Dự đoán")
axes[0].set_ylabel("Thực tế")
axes[0].set_title("Ma trận nhầm lẫn (tập test)")
fpr, tpr, _ = roc_curve((y_test == 0).astype(int), y_score)
axes[1].plot(fpr, tpr, color="#4C78A8", lw=2, label=f"SVM tốt nhất (AUC = {metrics['roc_auc']:.3f})")
axes[1].legend(loc="lower right")
axes[1].plot([0, 1], [0, 1], "--", color="grey", lw=1)
axes[1].set_xlabel("Tỉ lệ dương tính giả (FPR)")
axes[1].set_ylabel("Tỉ lệ dương tính thật (TPR)")
axes[1].set_title("Đường ROC, lớp dương = ác tính")
save(fig, "fig4.png")

# ---------------------------------------------------------------- 7. Đặc trưng quan trọng (Random Forest)
rf = Pipeline([("scaler", StandardScaler()),
               ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED))]).fit(X_train, y_train)
imp = pd.Series(rf.named_steps["clf"].feature_importances_, index=X.columns).sort_values().tail(10)
print("Top 5 đặc trưng (RF):", ", ".join(f"{k} = {v:.3f}" for k, v in imp[::-1].head(5).items()))
print(f"Random Forest trên test: accuracy = {accuracy_score(y_test, rf.predict(X_test)):.4f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(imp.index, imp.values, color="#72B7B2")
ax.set_xlabel("Mức độ quan trọng (giảm Gini trung bình)")
ax.set_title("10 đặc trưng quan trọng nhất theo Random Forest")
save(fig, "fig5.png")

# ---------------------------------------------------------------- 8. Lưu và nạp lại mô hình
joblib.dump(best, OUT.parent / "model.joblib")
reloaded = joblib.load(OUT.parent / "model.joblib")
sample = X_test.iloc[[0]]
print(f"Mô hình nạp lại dự đoán mẫu test đầu tiên: {CLASS_VI[int(reloaded.predict(sample)[0])]} "
      f"(thực tế: {CLASS_VI[int(y_test.iloc[0])]})")
