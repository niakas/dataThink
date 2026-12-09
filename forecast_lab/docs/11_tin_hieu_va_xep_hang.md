# 11. Từ dự báo đến tín hiệu MUA / GIỮ / TRÁNH

Mã: `forecast_lab/signals.py`

> ⚠️ Không phải khuyến nghị đầu tư.

## Các bước
1. **Lọc mô hình có kỹ năng**: chỉ giữ mô hình có IC > 0 trong backtest của chính mã đó; lấy top-k (mặc định 3). Nếu không có mô hình nào, dùng drift lịch sử và gắn nhãn "tín hiệu yếu".
2. **Huấn luyện lại trên toàn bộ dữ liệu** và dự báo lợi suất h phiên tới từ phiên gần nhất.
3. **Ensemble** theo trọng số IC: $\hat\mu = \sum_i w_i \hat y_i,\ w_i \propto IC_i$. Gộp mô hình giảm phương sai dự báo, một kết quả kinh điển (Bates & Granger 1969).
4. **Quan điểm chủ quan** (`--view MÃ:%:tin_cậy`), phiên bản đơn giản của Black-Litterman:
   $$\mu_{final} = (1-c)\,\hat\mu_{model} + c\,\mu_{view}$$
   Ví dụ bạn tin vàng sẽ tăng ~3% trong 20 phiên vì Fed sắp giảm lãi suất, mức tin 40%: `--view GC=F:+3:0.4`.
5. **Chuẩn hoá theo rủi ro**: $\sigma$ = độ biến động h phiên dự báo bởi GARCH (dự phòng: độ lệch chuẩn 60 phiên × √h).
   $$\text{score} = \frac{\mu_{final}}{\sigma}$$
   Đây là "Sharpe kỳ vọng" của cược: cùng kỳ vọng +2%, tài sản biến động thấp hấp dẫn hơn.
6. **Xác suất tăng (ước tính)**: $P(\text{tăng}) \approx \Phi(\text{score})$, giả định phân phối chuẩn. Chỉ là xấp xỉ thô.
7. **Nhãn hành động**:
   | Điều kiện | Nhãn |
   |---|---|
   | score ≥ 0,25 và mô hình tốt nhất có IC > 0,02, hit > 50% | **MUA** |
   | score ≥ 0,25 nhưng kỹ năng chưa đủ | MUA (tín hiệu yếu) |
   | score ≤ −0,25 | **TRÁNH/BÁN** (hoặc "tín hiệu yếu") |
   | còn lại | GIỮ/THEO DÕI |

   Ngưỡng 0,25 tương ứng xác suất tăng ước tính ~60%.

## Từ tín hiệu đến danh mục (việc bạn tự quyết)
- **Định cỡ vị thế** theo rủi ro: tỷ trọng ∝ score / σ (hoặc Kelly phân số, ví dụ ¼ Kelly), không dồn hết vào mã đứng đầu.
- **Đa dạng hoá**: vàng thường tương quan thấp với cổ phiếu, là thành phần phòng thủ tốt.
- **Cắt lỗ / chốt lời** và **giới hạn tổng rủi ro** quan trọng hơn độ chính xác dự báo.
- Chạy lại định kỳ (hàng tuần nếu h = 5) để cập nhật.

## Tham khảo
- Bates & Granger (1969), *The Combination of Forecasts*.
- Black & Litterman (1992), *Global Portfolio Optimization*.
- Kelly (1956); Thorp, *The Kelly Criterion in Blackjack, Sports Betting and the Stock Market*.
