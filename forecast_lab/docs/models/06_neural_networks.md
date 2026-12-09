# 06. Mạng nơ-ron: MLP và LSTM

Mã: `forecast_lab/models/ml.py::MLPModel`, `forecast_lab/models/deep.py::LSTMModel` · Tên: `mlp`, `lstm`

## MLP (Multi-Layer Perceptron)
Hàm phi tuyến xếp lớp:
$$h^{(1)} = \text{ReLU}(W_1 x + b_1),\quad h^{(2)} = \text{ReLU}(W_2 h^{(1)} + b_2),\quad \hat y = w^\top h^{(2)} + b$$
- Dự án: 2 lớp ẩn (32, 16), phạt L2 `alpha=0.01`, **early stopping** trên 15% dữ liệu train cuối.
- Theo Gu-Kelly-Xiu (2020), mạng **nông** (1–3 lớp) dự báo lợi suất tốt nhất; mạng sâu hơn không giúp vì dữ liệu nhiễu.

## LSTM (Long Short-Term Memory)
Mạng hồi quy đọc **chuỗi** 30 phiên gần nhất của vector feature, giữ "bộ nhớ" $c_t$ được điều khiển bởi các cổng:
$$
\begin{aligned}
f_t &= \sigma(W_f[h_{t-1},x_t]+b_f) &&\text{cổng quên}\\
i_t &= \sigma(W_i[h_{t-1},x_t]+b_i) &&\text{cổng vào}\\
o_t &= \sigma(W_o[h_{t-1},x_t]+b_o) &&\text{cổng ra}\\
c_t &= f_t\odot c_{t-1} + i_t\odot\tanh(W_c[h_{t-1},x_t]+b_c)\\
h_t &= o_t\odot\tanh(c_t)
\end{aligned}
$$
Dự báo $\hat y = w^\top h_T$ (trạng thái ở phiên cuối của cửa sổ).

### Cài đặt trong dự án
- 1 lớp LSTM, 32 đơn vị ẩn, dropout 0,2, loss **Huber** (bền với ngoại lai), AdamW, cắt gradient, early stopping (patience 6).
- Feature chuẩn hoá theo thống kê train và cắt ở ±5σ.

## Những lưu ý thực tế (quan trọng)
1. **Ít dữ liệu**: 10 năm dữ liệu ngày ≈ 2.500 mẫu, quá ít cho deep learning. Các quỹ dùng LSTM thường có dữ liệu tần suất cao hoặc hàng nghìn mã.
2. **Không ổn định**: kết quả thay đổi theo seed; nên chạy nhiều seed và lấy trung bình (ensemble).
3. **Video YouTube "LSTM dự báo giá chính xác 99%"** thường mắc lỗi: dự báo *giá* (không phải lợi suất) nên mô hình chỉ học "giá mai ≈ giá hôm nay", hoặc chuẩn hoá trên toàn bộ dữ liệu (rò rỉ tương lai). Dự án này dự báo **lợi suất**, chuẩn hoá **chỉ trên train**, và luôn so với random walk.

## Tham khảo
- Hochreiter & Schmidhuber (1997), *Long Short-Term Memory*.
- Fischer & Krauss (2018), *Deep learning with LSTM networks for financial market predictions*.
- Gu, Kelly & Xiu (2020).
