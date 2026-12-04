# 12. Lộ trình xây dựng từng bước

Mỗi bước là một "thí nghiệm": chạy, đọc `report.md`, ghi lại điều học được, rồi mới sang bước sau.

## ✅ Bước 0: Chạy được pipeline (MVP hiện tại)
`python run.py --watchlist demo --models fast` → mọi thứ chạy trên dữ liệu mô phỏng.

## ✅ Bước 1: Baseline trên dữ liệu thật
`python run.py --watchlist gold --models baseline arima garch`
Câu hỏi: vàng có quán tính không (`naive_momentum` có IC > 0)? GARCH có thắng drift không?

## ✅ Bước 2: Mô hình ML trên feature
`python run.py --watchlist gold --exog gold --models default`
Câu hỏi: Ridge/LightGBM có R²_OOS > 0 không? Feature ngoại sinh (DXY, lãi suất) có giúp không (so sánh có/không `--exog`)?

## ✅ Bước 3: Deep learning
`pip install torch` rồi `python run.py --watchlist us --models deep baseline`
Câu hỏi: LSTM/Transformer có thắng MLP và Ridge không, sau khi tính thời gian huấn luyện?

## ⏭️ Bước 4: Mô hình gộp nhiều mã (panel / cross-sectional)
Huấn luyện **một** LightGBM trên tất cả mã cùng lúc, target là lợi suất *tương đối* so với trung bình thị trường. Đây là cách quỹ quant chọn cổ phiếu (xếp hạng trong rổ VN30/S&P 500). Nhiều dữ liệu hơn 30–500 lần so với từng mã riêng.

## ⏭️ Bước 5: Feature cơ bản & vĩ mô
Thêm P/E, P/B, ROE (vnstock `finance`), lãi suất thực (FRED), dòng tiền khối ngoại. Đo mức cải thiện IC.

## ⏭️ Bước 6: Tối ưu siêu tham số an toàn
Optuna + cross-validation theo thời gian (purged K-fold) **chỉ trên giai đoạn trước test**. Giữ 1 năm cuối làm "hộp khoá" chỉ mở một lần.

## ⏭️ Bước 7: Danh mục & quản lý rủi ro
Từ score → tỷ trọng (risk parity / mean-variance có giới hạn), backtest danh mục nhiều mã, so với VN-Index / S&P 500 / 60-40.

## ⏭️ Bước 8: Tự động hoá
Lịch chạy hàng tuần, lưu lịch sử tín hiệu, dashboard theo dõi dự báo vs thực tế (**paper trading** ít nhất 3–6 tháng trước khi dùng tiền thật).

## ⏭️ Bước 9 (nâng cao)
- Foundation model chuỗi thời gian (Chronos, TimesFM) zero-shot.
- Feature cảm xúc tin tức tiếng Việt bằng LLM.
- Mô hình chế độ thị trường (HMM) để bật/tắt chiến lược.
