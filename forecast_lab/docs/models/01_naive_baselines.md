# 01. Mô hình cơ sở (Naive baselines)

Mã: `forecast_lab/models/naive.py` · Tên: `naive_zero`, `naive_mean`, `naive_momentum`

## Tại sao cần baseline?
Trong tài chính, **"không biết gì" là một đối thủ rất mạnh**. Hầu hết mô hình phức tạp thua random walk khi kiểm thử ngoài mẫu (Meese & Rogoff 1983 chỉ ra điều này với tỷ giá, và kết luận vẫn đúng đến nay). Một mô hình chỉ đáng dùng khi thắng baseline **ngoài mẫu, sau phí, trên nhiều tài sản**.

## 1. Random walk (`naive_zero`)
Giả định log giá là bước ngẫu nhiên:

$$\log P_{t+1} = \log P_t + \varepsilon_{t+1}, \quad \mathbb{E}[\varepsilon]=0$$

⇒ dự báo lợi suất h ngày $\hat y_t = 0$. Đây là mốc cho chỉ số **R²_OOS** (Campbell-Thompson):

$$R^2_{OOS} = 1 - \frac{\sum (y_t - \hat y_t)^2}{\sum y_t^2}$$

$R^2_{OOS} > 0$ ⇔ mô hình tốt hơn random walk.

## 2. Random walk có drift (`naive_mean`)
$\hat y_t = h \cdot \bar r$, với $\bar r$ là lợi suất ngày trung bình 3 năm gần nhất. Phản ánh "cổ phiếu/vàng về dài hạn thường tăng". Chiến lược long-only của nó ≈ Mua & Giữ.

## 3. Momentum đơn giản (`naive_momentum`)
$\hat y_t = k \cdot (\log P_t - \log P_{t-h})$, với $k$ ước lượng bằng hồi quy không hệ số chặn trên tập train và bị giới hạn trong [-1, 1].
- $k > 0$: **quán tính** (time-series momentum, Moskowitz-Ooi-Pedersen 2012), mạnh ở hàng hoá, vàng, chỉ số trong khung 1–12 tháng.
- $k < 0$: **đảo chiều ngắn hạn** (short-term reversal), hay gặp ở cổ phiếu riêng lẻ trong khung 1 tuần – 1 tháng.

## Khi nào dùng
Luôn luôn. `run.py` tự động thêm `naive_zero` vào mọi lần chạy.

## Tham khảo
- Meese & Rogoff (1983), *Empirical exchange rate models of the seventies*.
- Campbell & Thompson (2008), *Predicting Excess Stock Returns Out of Sample*.
- Moskowitz, Ooi & Pedersen (2012), *Time Series Momentum*.
