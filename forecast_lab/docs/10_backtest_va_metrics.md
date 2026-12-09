# 10. Walk-forward backtest và chỉ số đánh giá

Mã: `forecast_lab/backtest.py`, `forecast_lab/metrics.py`

## Vì sao không dùng train/test ngẫu nhiên
Chia ngẫu nhiên (như `train_test_split` mặc định) cho mô hình "nhìn thấy tương lai": hôm nay ở test nhưng ngày mai ở train. Kết quả đẹp giả tạo. Với chuỗi thời gian, **luôn huấn luyện trên quá khứ, kiểm tra trên tương lai**.

## Walk-forward (expanding window)
```
fold 1: [==== train ====]..[test]
fold 2: [====== train ======]..[test]
fold 3: [======== train ========]..[test]
                              ↑ purge h phiên
```
- `min_train` = 756 phiên (~3 năm) cho lần huấn luyện đầu.
- Huấn luyện lại sau mỗi `step` = 63 phiên.
- `--max-train N` → cửa sổ **trượt** (chỉ dùng N phiên gần nhất), hợp khi thị trường thay đổi cấu trúc.
- **Purge**: nhãn của h dòng train cuối dùng giá nằm trong giai đoạn test ⇒ bỏ các dòng đó (López de Prado 2018).

## Chỉ số độ chính xác

| Chỉ số | Công thức | Đọc thế nào |
|---|---|---|
| RMSE / MAE | $\sqrt{\overline{e^2}}$ / $\overline{\lvert e\rvert}$ | Nhỏ hơn là tốt hơn, nhưng mô hình dự báo ~0 luôn có RMSE thấp ⇒ không đủ |
| **R²_OOS** | $1-\sum e^2/\sum y^2$ | > 0 ⇔ thắng random walk. 0,5–2% đã là rất tốt |
| **Hit rate** | % dự báo đúng chiều tăng/giảm | 50% = tung đồng xu. 52–55% là thực tế tốt |
| **IC** (Information Coefficient) | Tương quan hạng Spearman giữa dự báo và thực tế | Chỉ số chính của quỹ quant. 0,02–0,05 tốt; > 0,1 rất hiếm |
| **Diebold-Mariano** | Kiểm định sai số mô hình vs random walk, phương sai HAC | `dm_pvalue < 0,05` và `dm_stat < 0` ⇒ thắng có ý nghĩa thống kê |

**Định luật cơ bản của quản lý chủ động** (Grinold): $IR \approx IC \times \sqrt{\text{số cược độc lập mỗi năm}}$. IC nhỏ vẫn sinh lời được nếu áp dụng trên nhiều mã, nhiều lần. Đó là lý do quỹ lớn đa dạng hoá rộng.

## Chỉ số giao dịch giả lập
Chiến lược đơn giản: cuối phiên t, nếu dự báo > 0 thì nắm giữ trong phiên t+1, ngược lại cầm tiền. Trừ phí `--cost-bps` mỗi lần đổi vị thế.
- **Lợi nhuận năm hoá**, **độ biến động năm hoá**
- **Sharpe** = lợi suất trung bình / độ lệch chuẩn × √252. So với `bh_sharpe` (Mua & Giữ)
- **Max drawdown**: mức sụt giảm lớn nhất từ đỉnh
- **Exposure**: % thời gian có vị thế

## Cạm bẫy backtest (đọc kỹ)
1. **Overfitting do thử nhiều**: thử 100 mô hình thì vài cái sẽ "thắng" do may mắn. Bailey & López de Prado gọi đây là *backtest overfitting*; dùng Deflated Sharpe Ratio hoặc giữ lại một giai đoạn cuối **chưa bao giờ nhìn** để kiểm tra lần cuối.
2. **Survivorship bias**: chỉ test các mã còn niêm yết hôm nay (đã sống sót) ⇒ lạc quan quá.
3. **Nhãn chồng lấn**: với h = 5, các nhãn liên tiếp dùng chung 4 ngày ⇒ số quan sát hiệu dụng ≈ n/h; DM test đã hiệu chỉnh HAC.
4. **Phí & thanh khoản**: chiến lược đổi vị thế liên tục có thể lãi trước phí, lỗ sau phí. Tăng `--cost-bps` để kiểm tra độ bền.
5. **Thay đổi chế độ**: 2020 (COVID), 2022 (lãi suất tăng) khác hẳn 2015–2019. Xem đường equity, không chỉ con số tổng.

## Tham khảo
- López de Prado (2018), *Advances in Financial Machine Learning*, chương 7, 11, 12.
- Diebold & Mariano (1995), *Comparing Predictive Accuracy*.
- Grinold & Kahn, *Active Portfolio Management*.
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*.
