# Phần B – Tìm hiểu thư viện Scikit-learn: Machine Learning với Python

Bài tập nhóm môn **Lập trình Python (COMP1804)** – Trường Đại học Sư phạm TP. Hồ Chí Minh.
Sinh viên: Võ Tấn Thiện – 50.01.104.153.

Ví dụ minh họa trọn quy trình học máy có giám sát bằng Scikit-learn trên bộ dữ liệu
**Breast Cancer Wisconsin (Diagnostic)** (569 mẫu, 30 đặc trưng, có sẵn trong `sklearn.datasets`).

## Nội dung `sklearn_demo.py`

| Bước | Nội dung | Hàm / lớp chính |
|---|---|---|
| 1 | Nạp và khám phá dữ liệu | `load_breast_cancer(as_frame=True)` |
| 2 | Chia train/test 80/20, giữ tỉ lệ lớp | `train_test_split(stratify=y)` |
| 3 | So sánh KNN có / không chuẩn hóa | `StandardScaler`, `Pipeline`, `cross_val_score` |
| 4 | So sánh 5 mô hình bằng kiểm định chéo 5-fold | `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC` |
| 5 | Tìm C, gamma tốt nhất cho SVM | `GridSearchCV` |
| 6 | Đánh giá trên tập test | `confusion_matrix`, `classification_report`, `roc_curve`, `roc_auc_score` |
| 7 | Độ quan trọng đặc trưng | `RandomForestClassifier.feature_importances_` |
| 8 | Lưu và nạp lại mô hình | `joblib.dump`, `joblib.load` |

## Cách chạy

```bash
pip install -r requirements.txt
python sklearn_demo.py
```

Kết quả: các hình `fig/fig1.png` … `fig/fig5.png`, mô hình `model.joblib`, và các số liệu in ra màn hình.
Mọi bước dùng `random_state=42` nên kết quả lặp lại được.

## Kết quả chính (scikit-learn 1.9.1)

- KNN: accuracy CV 0,941 khi chưa chuẩn hóa, 0,963 khi có `StandardScaler`.
- CV 5-fold: Logistic Regression 0,978; SVM 0,969; KNN 0,963; Random Forest 0,963; Decision Tree 0,917.
- GridSearchCV: tốt nhất `C = 10, gamma = 0.01`, F1-macro CV 0,974.
- Tập test (114 mẫu): accuracy 0,982, recall lớp ác tính 0,976, ROC-AUC 0,998.

## Hình minh họa

| | |
|---|---|
| ![Dữ liệu](fig/fig1.png) | ![So sánh mô hình](fig/fig2.png) |
| Phân bố dữ liệu | So sánh 5 mô hình (CV 5-fold) |
| ![GridSearchCV](fig/fig3.png) | ![Tập test](fig/fig4.png) |
| F1-macro theo C, gamma của SVM | Ma trận nhầm lẫn và đường ROC |

![Đặc trưng quan trọng](fig/fig5.png)

## Lưu ý phiên bản

Mã chạy được với scikit-learn từ 1.2 trở lên. Đường ROC dùng `decision_function` của SVM thay cho
`SVC(probability=True)`, vì tham số `probability` đã bị đánh dấu ngừng hỗ trợ từ bản 1.9.
