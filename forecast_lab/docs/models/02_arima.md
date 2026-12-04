# 02. ARIMA

Mã: `forecast_lab/models/statistical.py::ARIMAModel` · Tên: `arima`

## Ý tưởng
Giá trị tương lai là tổ hợp tuyến tính của **các giá trị quá khứ** (AR) và **các cú sốc quá khứ** (MA).

ARIMA(p, d, q):
- **AR(p)** – tự hồi quy: $y_t = c + \phi_1 y_{t-1} + \dots + \phi_p y_{t-p} + \varepsilon_t$
- **I(d)** – lấy sai phân d lần để chuỗi dừng (stationary). Giá không dừng, nhưng **lợi suất** (sai phân của log giá) gần dừng ⇒ dùng d = 1 trên log giá, tương đương d = 0 trên lợi suất.
- **MA(q)** – trung bình trượt của nhiễu: $+\ \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q}$

Dự án dùng ARMA(1,1) trên lợi suất ngày $r_t$ (sau khi trừ trung bình):
$$r_t = \phi r_{t-1} + \varepsilon_t + \theta \varepsilon_{t-1}$$

## Ước lượng & dự báo
- Tham số ước lượng bằng **hợp lý cực đại (MLE)** qua bộ lọc Kalman (statsmodels, dạng không gian trạng thái).
- Dự báo h bước: $\hat r_{t+k|t} = Z\, T^{k-1}\, a_{t+1|t}$, cộng dồn k = 1..h. Trong walk-forward, tham số cố định giữa hai lần huấn luyện lại, còn trạng thái $a_{t+1|t}$ được cập nhật mỗi ngày bằng dữ liệu đến t, nên vừa nhanh vừa không nhìn trước.

## Chọn p, q
- Xem **ACF/PACF**: PACF cắt sau trễ p → AR(p); ACF cắt sau trễ q → MA(q).
- Hoặc tối thiểu **AIC/BIC** (`pmdarima.auto_arima`).
- Kiểm tra phần dư bằng **Ljung-Box**: phần dư nên là nhiễu trắng.
- Kiểm tra tính dừng bằng **ADF test**.

## Điểm mạnh / yếu
| + | − |
|---|---|
| Dễ hiểu, nền tảng của mọi môn chuỗi thời gian | Chỉ nắm bắt quan hệ **tuyến tính** |
| Nhanh, có khoảng tin cậy | Tự tương quan của lợi suất tài sản lỏng gần 0 ⇒ dự báo gần như hằng số |
| Tốt cho dữ liệu kinh tế vĩ mô, doanh số | Không mô hình hoá biến động thay đổi (→ GARCH) |

Kỳ vọng thực tế: ARIMA trên lợi suất cổ phiếu/vàng **hiếm khi thắng random walk**. Giá trị chính của nó là làm baseline thống kê và để học.

## Mở rộng
- **ARIMAX**: thêm biến ngoại sinh (lãi suất, DXY).
- **SARIMA**: thêm mùa vụ.
- **VAR**: nhiều chuỗi cùng lúc (vàng, USD, lãi suất ảnh hưởng lẫn nhau).

## Tham khảo
- Box & Jenkins (1970), *Time Series Analysis: Forecasting and Control*.
- Hyndman & Athanasopoulos, *FPP3*, chương 9.
