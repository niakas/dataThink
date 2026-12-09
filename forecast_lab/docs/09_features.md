# 09. Đặc trưng (features) và biến mục tiêu

Mã: `forecast_lab/features.py`

## Biến mục tiêu
$$y_t = \log\frac{P_{t+h}}{P_t}$$
Dự báo **lợi suất log**, không phải giá, vì: (1) lợi suất gần dừng, giá thì không; (2) so sánh được giữa các mã; (3) tránh ảo giác "dự báo giá chính xác 99%" (giá mai ≈ giá hôm nay là đúng một cách vô nghĩa).

## Các nhóm feature (tất cả chỉ dùng dữ liệu ≤ ngày t)

| Nhóm | Feature | Hiện tượng kinh tế |
|---|---|---|
| Lợi suất trễ | `ret_1, ret_2, ret_3, ret_5, ret_10, ret_20` | Đảo chiều ngắn hạn / quán tính |
| Momentum | `mom_60` (bỏ 5 phiên gần), `mom_120_20` (kiểu "12-1") | Time-series momentum (Jegadeesh-Titman 1993, Moskowitz 2012) |
| Biến động | `vol_5, vol_20, vol_60, vol_ratio, hl_range` | Cụm biến động; biến động cao thường đi kèm lợi suất kỳ vọng thay đổi |
| Xu hướng / mean-reversion | `dist_sma20/50/200`, `bb_pctb`, `drawdown_252` | Giá xa trung bình động; khoảng cách tới đỉnh 1 năm |
| Chỉ báo kỹ thuật | `rsi_14`, `macd_hist` | Quá mua/quá bán, động lượng |
| Khối lượng | `volume_z` | Khối lượng bất thường báo hiệu thông tin mới |
| Lịch | `dow`, `month_sin` | Hiệu ứng ngày trong tuần / tháng (thường yếu) |
| Ngoại sinh (`--exog`) | lợi suất 1/5/20 ngày của DXY, ^TNX, VIX, S&P 500 | Vàng ↔ USD & lãi suất thực; cổ phiếu ↔ thị trường chung |

## Nguyên tắc chống rò rỉ dữ liệu (data leakage)
1. Feature tại t chỉ dùng giá đến t (dùng `rolling`, `shift` dương).
2. Chuẩn hoá (scaler) **fit trên train**, áp dụng cho test.
3. Không điền NaN bằng giá trị tương lai (`bfill`).
4. Dữ liệu ngoại sinh căn theo ngày của mã chính bằng `ffill` (chỉ lấy giá trị đã biết).
5. Giá đã điều chỉnh cổ tức/chia tách (`auto_adjust=True`) để lợi suất không bị nhảy giả.

## Ý tưởng feature cho các bước sau
- **Cơ bản (cổ phiếu)**: P/E, P/B, ROE, tăng trưởng lợi nhuận, ngày công bố KQKD (vnstock có API báo cáo tài chính).
- **Vĩ mô (vàng)**: lợi suất thực TIPS (FRED: DFII10), lạm phát kỳ vọng, dòng tiền ETF vàng.
- **Cross-sectional**: xếp hạng momentum của mã so với toàn thị trường (quan trọng nhất cho chọn cổ phiếu).
- **Tâm lý**: điểm cảm xúc tin tức (dùng LLM/FinBERT), Google Trends.
- **Dòng tiền VN**: khối ngoại mua/bán ròng, tự doanh.
