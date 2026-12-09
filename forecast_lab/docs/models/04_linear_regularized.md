# 04. Hồi quy tuyến tính có chính quy hoá (Ridge, Lasso)

Mã: `forecast_lab/models/ml.py` · Tên: `ridge`, `lasso`

## Bài toán
Dự báo lợi suất h ngày tới $y_t$ từ vector feature $x_t$ (momentum, biến động, RSI...; xem [09_features](../09_features.md)):
$$\hat y_t = \beta_0 + x_t^\top \beta$$

OLS thuần dễ **quá khớp (overfit)** vì feature nhiều, tương quan nhau (ret_5 và ret_10 chồng lấn), và nhiễu rất lớn. Giải pháp: phạt độ lớn hệ số.

## Ridge (L2)
$$\min_\beta \sum_t (y_t - x_t^\top\beta)^2 + \lambda \lVert\beta\rVert_2^2$$
- Co các hệ số về gần 0, **không bằng 0**. Ổn định khi feature tương quan.
- Tương đương góc nhìn Bayes: prior $\beta \sim \mathcal N(0, \sigma^2/\lambda)$, tức "tin rằng tín hiệu yếu", rất hợp với tài chính.

## Lasso (L1)
$$\min_\beta \sum_t (y_t - x_t^\top\beta)^2 + \lambda \lVert\beta\rVert_1$$
- Đẩy nhiều hệ số **về đúng 0** ⇒ tự chọn feature, dễ giải thích.
- Kém ổn định khi các feature tương quan cao (chọn ngẫu nhiên một trong nhóm).
- **Elastic Net** trộn L1 + L2.

## Chọn λ
Cross-validation **theo thời gian** (`TimeSeriesSplit`), không xáo trộn ngẫu nhiên, vì xáo trộn làm rò rỉ tương lai vào quá khứ. Ridge dùng `RidgeCV` (leave-one-out hiệu quả), Lasso dùng `LassoCV` với `TimeSeriesSplit(4)`.

## Chuẩn hoá
Feature được `StandardScaler` (trung bình 0, độ lệch chuẩn 1) **trên dữ liệu train** trước khi phạt, nếu không thì hình phạt không công bằng giữa các feature có thang đo khác nhau.

## Vì sao ngành vẫn dùng nhiều
- Nhanh, khó overfit, dễ giải thích ("lợi suất tuần tới tăng 0,1% khi momentum 60 ngày tăng 1 độ lệch chuẩn").
- Là nền của **mô hình nhân tố** (factor model) và của nhiều chiến lược thống kê.
- Với tỷ lệ tín hiệu/nhiễu thấp, mô hình đơn giản thường thắng mô hình phức tạp.

## Tham khảo
- Hoerl & Kennard (1970), Ridge; Tibshirani (1996), Lasso.
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, chương 3 (miễn phí).
