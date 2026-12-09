# Forecast Lab: phòng thí nghiệm dự báo giá cổ phiếu & vàng

> ⚠️ **Không phải lời khuyên đầu tư.** Đây là công cụ nghiên cứu/học tập. Giá tài sản trong ngắn hạn gần như ngẫu nhiên. Một mô hình "đẹp" trong backtest vẫn có thể thua lỗ thật.

Khung dự báo theo kiểu các quỹ định lượng (quant) vận hành: **dữ liệu → đặc trưng → nhiều mô hình → walk-forward backtest → so sánh với baseline → gộp mô hình → tín hiệu điều chỉnh theo rủi ro**. Mỗi mô hình có một file lý thuyết riêng trong `docs/`.

## 1. Cài đặt (Windows / macOS / Linux)

```bash
cd forecast_lab
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install tabulate             # để xuất bảng markdown
# tuỳ chọn:
pip install torch prophet vnstock
```

## 2. Chạy nhanh

```bash
# (a) Không cần mạng: dữ liệu mô phỏng, để kiểm tra mọi thứ chạy được
python run.py --watchlist demo --models fast

# (b) Vàng: futures GC=F, ETF GLD/IAU, ETF mỏ vàng GDX, có thêm feature USD index, lợi suất trái phiếu 10 năm, VIX
python run.py --watchlist gold --exog gold --horizon 5

# (c) Cổ phiếu Mỹ, so sánh tất cả mô hình (gồm LSTM/Transformer nếu đã cài torch)
python run.py --watchlist us --models all --horizon 5

# (d) Cổ phiếu Việt Nam (vnstock)
python run.py --tickers FPT.VN HPG.VN VCB.VN --horizon 10

# (e) Dữ liệu tự nhập (vd giá vàng SJC) + quan điểm chủ quan của bạn
python run.py --tickers data/manual/vi_du_gia_vang_tu_nhap.csv --horizon 20 ^
              --view vi_du_gia_vang_tu_nhap:+2:0.3
```

Mỗi lần chạy tạo thư mục `outputs/<thời_gian>/` gồm:

| File | Nội dung |
|---|---|
| `report.md` | Báo cáo đầy đủ: xếp hạng gợi ý, bảng xếp hạng mô hình, chi tiết từng mã |
| `signals.csv` | Gợi ý MUA / GIỮ / TRÁNH, lợi suất kỳ vọng, rủi ro, score, xác suất tăng ước tính |
| `model_comparison.csv` | Mọi chỉ số cho từng cặp (mã, mô hình) |
| `leaderboard.csv` | Trung bình theo mô hình |
| `oos_predictions.csv` | Toàn bộ dự báo ngoài mẫu, để tự phân tích thêm |
| `equity_curves.png` | Đường giá trị danh mục giả lập của từng mô hình so với Mua & Giữ |

### Các tham số quan trọng

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--horizon` | 5 | Dự báo lợi suất bao nhiêu phiên tới (5 ≈ 1 tuần, 20 ≈ 1 tháng) |
| `--models` | default | Nhóm `baseline`, `fast`, `default`, `deep`, `all`, hoặc tên cụ thể |
| `--min-train` | 756 | Số phiên tối thiểu để huấn luyện lần đầu (~3 năm) |
| `--step` | 63 | Huấn luyện lại sau mỗi bao nhiêu phiên (~1 quý) |
| `--max-train` | không | Đặt số để dùng cửa sổ trượt thay vì mở rộng |
| `--cost-bps` | 10 | Phí + trượt giá mỗi lần đổi vị thế (0,1%) |
| `--view` | | `MÃ:%kỳ_vọng:tin_cậy`, trộn quan điểm của bạn vào dự báo |
| `--top-k` | 3 | Số mô hình tốt nhất được gộp để ra tín hiệu |

## 2b. Giao diện web (FastAPI + React)

Chạy backtest từ trình duyệt: chọn mã / watchlist / tải CSV lên, chọn mô hình và khoảng ngày, bấm chạy. Job chạy nền,
tiến độ và log cập nhật realtime; xong thì xem tín hiệu, bảng xếp hạng, biểu đồ nến + đường equity tương tác
(zoom, kéo, tooltip, bật/tắt từng mô hình), dự báo vs thực tế, và tải các file kết quả.

Cần thêm **Node.js 20+** (https://nodejs.org) cho frontend.

**Cách 1: chế độ phát triển (2 cửa sổ terminal, sửa code tự reload)**

```bash
# Terminal 1: backend, từ thư mục forecast_lab/ (đã activate .venv)
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000

# Terminal 2: frontend
cd web
npm install
npm run dev
```
Mở http://localhost:5173 . Vite tự chuyển các request `/api` sang backend ở cổng 8000.

**Cách 2: một tiến trình duy nhất (dùng hằng ngày)**

```bash
cd web && npm install && npm run build && cd ..
uvicorn api.main:app --port 8000
```
Mở http://localhost:8000 . Backend tự phục vụ frontend đã build trong `web/dist/`.

Tài liệu API tự sinh (Swagger): http://localhost:8000/docs . Các endpoint chính:

| Endpoint | Việc |
|---|---|
| `GET /api/meta` | Danh sách mô hình (và đã cài thư viện chưa), nhóm, watchlist, tham số mặc định |
| `POST /api/uploads` | Tải CSV (`date,close[,open,high,low,volume]`) lên `data/uploads/` |
| `POST /api/runs` | Tạo lần chạy (giống tham số của `run.py`), trả về id; job chạy nền |
| `GET /api/runs/{id}/events` | Server-Sent Events: tiến độ + log realtime |
| `GET /api/runs/{id}/results` | Bảng xếp hạng, so sánh từng mã, tín hiệu |
| `GET /api/runs/{id}/chart/{mã}` | Giá OHLCV + đường equity của từng mô hình |
| `GET /api/runs/{id}/predictions?ticker=&model=` | Dự báo ngoài mẫu vs thực tế |
| `GET /api/runs/{id}/files/{tên}` | Tải `report.md`, CSV, ảnh |
| `POST /api/runs/{id}/cancel`, `DELETE /api/runs/{id}` | Huỷ / xoá |

Kết quả mỗi lần chạy lưu ở `outputs/web/<id>/` (cùng định dạng với CLI, thêm `prices.csv`, `equity.json`, `run.json`),
nên vẫn xem lại được sau khi tắt server. Mặc định chạy tối đa 2 job song song. Chưa có đăng nhập: chỉ nên chạy trên máy
mình (localhost), đừng mở ra Internet.


## 3. Danh sách mô hình

| Tên | Nhóm | Ý tưởng một dòng | Lý thuyết |
|---|---|---|---|
| `naive_zero` | baseline | Random walk: ngày mai = hôm nay | [01](docs/models/01_naive_baselines.md) |
| `naive_mean` | baseline | Random walk + xu hướng trung bình lịch sử | [01](docs/models/01_naive_baselines.md) |
| `naive_momentum` | baseline | Lợi suất tới ∝ lợi suất vừa qua | [01](docs/models/01_naive_baselines.md) |
| `arima` | thống kê | Tự hồi quy + trung bình trượt trên lợi suất | [02](docs/models/02_arima.md) |
| `garch` | thống kê | Dự báo **độ biến động** (rủi ro), cụm biến động | [03](docs/models/03_garch.md) |
| `prophet` | thống kê | Xu hướng từng khúc + mùa vụ (Meta) | [08](docs/models/08_prophet.md) |
| `ridge`, `lasso` | ML tuyến tính | Hồi quy trên feature + chính quy hoá | [04](docs/models/04_linear_regularized.md) |
| `random_forest` | ML cây | Trung bình nhiều cây quyết định | [05](docs/models/05_tree_ensembles.md) |
| `lightgbm`, `xgboost` | ML cây | Gradient boosting, "vũ khí" phổ biến nhất của quant | [05](docs/models/05_tree_ensembles.md) |
| `mlp` | deep | Mạng nơ-ron truyền thẳng | [06](docs/models/06_neural_networks.md) |
| `lstm` | deep | Mạng hồi quy có bộ nhớ trên chuỗi 30 phiên | [06](docs/models/06_neural_networks.md) |
| `transformer` | deep | Cơ chế attention trên chuỗi 30 phiên | [07](docs/models/07_transformer.md) |

Tài liệu chung:
- [00. Các công ty lớn dự báo giá như thế nào](docs/00_tong_quan_nganh.md)
- [09. Đặc trưng (features)](docs/09_features.md)
- [10. Backtest walk-forward & chỉ số đánh giá](docs/10_backtest_va_metrics.md)
- [11. Từ dự báo đến tín hiệu mua/bán](docs/11_tin_hieu_va_xep_hang.md)
- [12. Lộ trình xây dựng từng bước](docs/12_lo_trinh.md)

## 4. Cấu trúc mã

```
forecast_lab/
├── run.py                      # CLI chính
├── api/                        # FastAPI: main.py (endpoint), jobs.py (job nền), pipeline.py
├── web/                        # React + Vite + lightweight-charts
├── forecast_lab/
│   ├── data/loaders.py         # yfinance, vnstock, CSV tự nhập, dữ liệu mô phỏng (+ cache)
│   ├── features.py             # tạo feature & target, chống nhìn trước tương lai
│   ├── models/
│   │   ├── base.py             # giao diện chung fit()/predict()
│   │   ├── naive.py            # baseline
│   │   ├── statistical.py      # ARIMA, GARCH, Prophet
│   │   ├── ml.py               # Ridge, Lasso, RF, LightGBM, XGBoost, MLP
│   │   ├── deep.py             # LSTM, Transformer (torch)
│   │   └── __init__.py         # REGISTRY + nhóm mô hình
│   ├── backtest.py             # walk-forward có purge
│   ├── metrics.py              # RMSE, R²oos, hit rate, IC, DM test, Sharpe, drawdown
│   ├── signals.py              # ensemble + chuẩn hoá rủi ro + nhãn hành động
│   └── report.py               # báo cáo markdown + biểu đồ
├── docs/                       # lý thuyết
└── data/raw (cache), data/manual (file tự nhập)
```

## 5. Thêm mô hình mới (3 bước)

```python
# forecast_lab/models/ml.py
class ElasticNetModel(TabularModel):
    name, doc = "elasticnet", "docs/models/04_linear_regularized.md"
    def make_estimator(self):
        return make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[.2,.5,.8]))
```
Rồi thêm `ElasticNetModel` vào danh sách trong `models/__init__.py`, chạy `python run.py --tickers GC=F --models baseline elasticnet`. Mô hình chuỗi thời gian (không dùng bảng feature) thì kế thừa `BaseModel` và tự cài `fit/predict` (xem `ARIMAModel`).

## 6. Nhập dữ liệu thủ công

File CSV tối thiểu 2 cột: `date,close` (thêm `open,high,low,volume` nếu có). Ví dụ giá vàng SJC tự ghi mỗi ngày: xem `data/manual/vi_du_gia_vang_tu_nhap.csv` (**số liệu minh hoạ, không phải giá thật**). Nên có ≥ 4 năm dữ liệu ngày để walk-forward có ý nghĩa; nếu ít hơn, giảm `--min-train` (vd 500) và `--step` (vd 21).

## 7. Cách đọc kết quả một cách tỉnh táo

1. **Luôn so với `naive_zero`.** Nếu `r2_oos ≤ 0` thì mô hình không dự báo tốt hơn "không biết gì".
2. **IC 0,02–0,05 đã được coi là tốt** trong ngành. IC > 0,2 trên dữ liệu thật gần như chắc chắn là lỗi (rò rỉ dữ liệu).
3. **Hit rate 52–55%** là thực tế. Đừng mong 70%.
4. **Sharpe chiến lược phải thắng Mua & Giữ sau phí**, trên nhiều mã, nhiều giai đoạn.
5. Tín hiệu "(tín hiệu yếu)" nghĩa là mô hình tốt nhất cũng chưa chứng minh được kỹ năng; coi như tham khảo.
