# 08. Prophet

Mã: `forecast_lab/models/statistical.py::ProphetModel` · Tên: `prophet` (cần `pip install prophet`)

## Mô hình
Prophet (Meta, 2017) là mô hình cộng tính:
$$y(t) = g(t) + s(t) + h(t) + \varepsilon_t$$
- $g(t)$: **xu hướng tuyến tính từng khúc**, tự phát hiện các điểm đổi hướng (changepoints); `changepoint_prior_scale` càng lớn thì xu hướng càng "mềm dẻo".
- $s(t)$: **mùa vụ** bằng chuỗi Fourier (tuần, năm).
- $h(t)$: hiệu ứng ngày lễ (vd Tết với chứng khoán VN).

Dự án áp dụng trên **log giá**, dự báo lợi suất h ngày $= \hat y(t+h) - \hat y(t)$.

## Điểm mạnh / yếu
| + | − |
|---|---|
| Dễ dùng, xử lý thiếu dữ liệu, ngày lễ | Thiết kế cho dữ liệu kinh doanh (lượt truy cập, doanh số) có mùa vụ rõ |
| Trực quan hoá xu hướng/mùa vụ tốt | Giá tài sản gần như không có mùa vụ ổn định ⇒ dễ ngoại suy xu hướng sai |
| | Chậm khi huấn luyện lại nhiều lần |

Prophet thường **thua random walk** trên giá cổ phiếu. Nó có mặt ở đây vì rất phổ biến trong các bài hướng dẫn, nên cần được kiểm chứng công bằng. Dùng tốt hơn cho: dự báo doanh thu doanh nghiệp, khối lượng giao dịch, nhu cầu vàng trang sức theo mùa cưới/Tết.

## Tham khảo
- Taylor & Letham (2018), *Forecasting at Scale*, The American Statistician.
