# 05. Tập hợp cây: Random Forest, LightGBM, XGBoost

Mã: `forecast_lab/models/ml.py` · Tên: `random_forest`, `lightgbm`, `xgboost`

## Cây quyết định
Chia không gian feature thành các ô bằng các câu hỏi "feature j ≤ ngưỡng?" và dự báo bằng trung bình y trong mỗi ô. Tự động nắm bắt **phi tuyến** và **tương tác**, ví dụ "momentum dương VÀ biến động thấp ⇒ tiếp tục tăng; momentum dương NHƯNG biến động cao ⇒ dễ đảo chiều".

Một cây đơn lẻ rất dễ overfit ⇒ gộp nhiều cây.

## Random Forest (bagging)
- Huấn luyện nhiều cây sâu trên **mẫu bootstrap** và tập con feature ngẫu nhiên, rồi lấy trung bình.
- Giảm **phương sai**. Ít tham số cần chỉnh.
- Dự án: 200 cây, `max_depth=5`, `min_samples_leaf=50` (lá lớn để chống nhiễu).

## Gradient Boosting (LightGBM, XGBoost)
Xây cây **tuần tự**, mỗi cây mới học phần sai số còn lại của các cây trước:
$$F_m(x) = F_{m-1}(x) + \eta\, f_m(x),\qquad f_m \approx -\nabla_{F} L(y, F_{m-1}(x))$$
- $\eta$ (learning rate) nhỏ + nhiều cây = tổng quát hoá tốt hơn.
- XGBoost thêm chính quy hoá vào hàm mục tiêu: $L + \gamma T + \tfrac12\lambda\lVert w\rVert^2$ (T: số lá, w: giá trị lá) và dùng xấp xỉ bậc hai (Newton).
- LightGBM: tách cây theo lá (*leaf-wise*), histogram, rất nhanh trên dữ liệu lớn.

### Tham số chính (và giá trị "thận trọng" dùng trong dự án)
| Tham số | Ý nghĩa | Giá trị |
|---|---|---|
| `n_estimators` × `learning_rate` | Tổng "lượng học" | 300 × 0,02 |
| `max_depth` / `num_leaves` | Độ phức tạp tương tác | 3–4 / 15 |
| `min_child_samples` / `min_child_weight` | Số mẫu tối thiểu ở lá, chống học nhiễu | 80 / 20 |
| `subsample`, `colsample_bytree` | Ngẫu nhiên hoá như RF | 0,8 / 0,7 |
| `reg_lambda` | Phạt L2 giá trị lá | 5 |

Với dữ liệu tài chính nhiễu, **cây nông + nhiều chính quy hoá** gần như luôn tốt hơn cây sâu.

## Vì sao đây là "vũ khí" phổ biến nhất
- Thắng phần lớn cuộc thi dữ liệu bảng, kể cả cuộc thi tài chính (Optiver, Jane Street, Numerai).
- Gu-Kelly-Xiu (2020): cây boosting và mạng nơ-ron nông là nhóm tốt nhất cho dự báo lợi suất cổ phiếu Mỹ.
- Có **feature importance / SHAP** để giải thích.

## Cạm bẫy
- Dễ overfit nếu tune quá nhiều trên cùng giai đoạn test ⇒ chỉ tune trên giai đoạn validation **trước** test.
- Không ngoại suy: cây không dự báo được giá trị ngoài vùng đã thấy.
- Một mã với vài nghìn dòng là **ít** với boosting. Gộp nhiều mã vào một mô hình (pooled/panel) thường tốt hơn; xem lộ trình bước 4.

## Tham khảo
- Breiman (2001), *Random Forests*.
- Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*.
- Chen & Guestrin (2016), XGBoost; Ke et al. (2017), LightGBM.
