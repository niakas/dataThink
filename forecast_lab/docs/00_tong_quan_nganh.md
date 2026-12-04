# 00. Các công ty lớn dự báo giá như thế nào?

## Sự thật cần biết trước

1. **Giả thuyết thị trường hiệu quả (EMH, Fama 1970):** giá đã phản ánh thông tin công khai, nên lợi suất ngắn hạn gần như không dự báo được. Thực tế thị trường "gần hiệu quả": có những lệch lạc nhỏ, tồn tại một thời gian rồi biến mất khi nhiều người khai thác.
2. **Tỷ lệ tín hiệu/nhiễu cực thấp.** R² ngoài mẫu của dự báo lợi suất tháng thường chỉ 0–2% (Campbell & Thompson 2008; Welch & Goyal 2008). Các quỹ lớn kiếm tiền nhờ **lợi thế nhỏ × rất nhiều tài sản × kỷ luật rủi ro × chi phí giao dịch thấp**, không nhờ một mô hình "thần thánh".
3. **Không ai dự báo giá chính xác.** Thứ họ dự báo là: (a) *thứ hạng tương đối* giữa các tài sản (cross-sectional), (b) *độ biến động/rủi ro* (dễ dự báo hơn nhiều), (c) *chế độ thị trường* (regime).

## Các họ mô hình đang được dùng trong ngành

| Họ | Ví dụ | Ai dùng / dùng để làm gì |
|---|---|---|
| **Mô hình nhân tố (factor models)** | Fama-French, Barra, Axioma | Gần như mọi quỹ: giải thích & dự báo lợi suất bằng giá trị, quy mô, momentum, chất lượng, biến động thấp |
| **Chuỗi thời gian kinh điển** | ARIMA, VAR, GARCH | Ngân hàng, bộ phận rủi ro: GARCH cho VaR, định giá quyền chọn, quản lý rủi ro |
| **ML trên bảng feature** | Ridge/Lasso, **LightGBM/XGBoost** | Quỹ quant (Two Sigma, Man AHL, WorldQuant...), thắng phần lớn cuộc thi Kaggle tài chính (Jane Street, Optiver, Numerai) |
| **Học sâu** | LSTM, Temporal Fusion Transformer, PatchTST | Dữ liệu tần suất cao, dữ liệu thay thế (tin tức, NLP), khi có rất nhiều dữ liệu |
| **Mô hình chế độ** | Hidden Markov, Markov-switching | Phân bổ tài sản chiến thuật, phát hiện khủng hoảng |
| **Kết hợp chủ quan** | Black-Litterman | Quản lý danh mục: trộn quan điểm chuyên gia với cân bằng thị trường |
| **Ensemble** | Trung bình nhiều mô hình | Gần như luôn ổn định hơn mô hình đơn lẻ |

Nghiên cứu nổi tiếng **Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning"** so sánh đúng các họ trên cho cổ phiếu Mỹ: cây (boosting/RF) và mạng nơ-ron nông thắng hồi quy tuyến tính, chủ yếu nhờ nắm bắt *tương tác phi tuyến* giữa các feature (vd momentum hoạt động khác nhau khi biến động cao/thấp). Nhưng R² tháng vẫn chỉ ~0,4%.

## Quy trình chuẩn (và dự án này mô phỏng lại)

```
Dữ liệu ──► Làm sạch ──► Feature ──► Nhiều mô hình ──► Walk-forward backtest
                                                           │
             Tín hiệu ◄── Chuẩn hoá rủi ro ◄── Ensemble ◄──┘ (chỉ giữ mô hình thắng baseline)
                │
                ▼
        Định cỡ vị thế, cắt lỗ, đa dạng hoá (quản lý rủi ro: phần quan trọng nhất)
```

## Riêng với vàng

Các yếu tố cơ bản thường dùng: **lãi suất thực** (lợi suất TIPS 10 năm, tương quan âm mạnh), **chỉ số USD (DXY)** (tương quan âm), **VIX / căng thẳng thị trường** (vàng là tài sản trú ẩn), lạm phát kỳ vọng, mua ròng của ngân hàng trung ương, dòng tiền ETF vàng. Trong dự án, `--exog gold` thêm DXY, lợi suất 10 năm (^TNX) và VIX làm feature.

Giá vàng SJC trong nước còn chịu thêm **chênh lệch với giá thế giới** do chính sách; khó dự báo bằng mô hình thuần giá, hãy nhập tay và dùng `--view` để đưa nhận định chính sách vào.

## Riêng với cổ phiếu Việt Nam

Biên độ dao động trần/sàn (HOSE ±7%), T+2, thanh khoản thấp ở mã nhỏ, dòng tiền nhà đầu tư cá nhân chi phối mạnh → momentum ngắn hạn và volume thường có tín hiệu hơn ở thị trường Mỹ, nhưng chi phí giao dịch và trượt giá cũng cao hơn (nên tăng `--cost-bps` lên 20–30).

## Tài liệu tham khảo
- Fama (1970), *Efficient Capital Markets*.
- Welch & Goyal (2008), *A Comprehensive Look at the Empirical Performance of Equity Premium Prediction*.
- Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine Learning*, Review of Financial Studies.
- López de Prado (2018), *Advances in Financial Machine Learning* (purging, embargo, backtest overfitting).
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (miễn phí online, otexts.com/fpp3).
