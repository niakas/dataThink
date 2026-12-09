# 03. GARCH: dự báo độ biến động (rủi ro)

Mã: `forecast_lab/models/statistical.py::GARCHModel` · Tên: `garch`

## Vì sao quan trọng nhất trong thực tế
Lợi suất khó dự báo, nhưng **độ biến động thì dự báo được khá tốt**: ngày biến động mạnh thường theo sau bởi ngày biến động mạnh (*volatility clustering*). Ngân hàng dùng GARCH để tính **VaR**, định giá quyền chọn, và định cỡ vị thế. Trong dự án, GARCH còn cung cấp mẫu số cho **score = lợi suất kỳ vọng / rủi ro**.

## Mô hình AR(1)-GARCH(1,1)
Phương trình trung bình:
$$r_t = \mu + \phi r_{t-1} + \varepsilon_t,\qquad \varepsilon_t = \sigma_t z_t,\ z_t \sim t_\nu$$

Phương trình phương sai:
$$\sigma_t^2 = \omega + \alpha\, \varepsilon_{t-1}^2 + \beta\, \sigma_{t-1}^2$$

- $\alpha$: phản ứng với cú sốc mới (tin tức).
- $\beta$: độ "dai dẳng" của biến động. Với cổ phiếu/vàng, thường $\alpha \approx 0{,}05$–$0{,}1$, $\beta \approx 0{,}85$–$0{,}93$.
- $\alpha + \beta < 1$: biến động quay về mức dài hạn $\bar\sigma^2 = \omega/(1-\alpha-\beta)$.
- Phân phối **Student-t** để mô tả "đuôi dày" (biến động cực đoan xảy ra thường hơn phân phối chuẩn).

## Dự báo h bước
$$\hat\sigma^2_{t+k|t} = \bar\sigma^2 + (\alpha+\beta)^{k-1}\,(\hat\sigma^2_{t+1|t} - \bar\sigma^2)$$
Độ biến động lợi suất h ngày $= \sqrt{\sum_{k=1}^{h} \hat\sigma^2_{t+k|t}}$.

## Ước lượng
MLE với thư viện `arch`. Lợi suất nhân 100 (đơn vị %) để thuật toán tối ưu ổn định.

## Biến thể
- **EGARCH / GJR-GARCH**: tin xấu làm tăng biến động mạnh hơn tin tốt (*leverage effect*, rõ ở cổ phiếu). Đổi trong mã: `arch_model(..., vol="GARCH", o=1)` → GJR.
- **Realized volatility / HAR-RV** (Corsi 2009): dùng dữ liệu trong ngày, chính xác hơn khi có dữ liệu tick.

## Kiểm tra
- So sánh $\hat\sigma$ với biến động thực hiện bằng loss **QLIKE**.
- Phần dư chuẩn hoá $z_t$ bình phương không còn tự tương quan (Ljung-Box).

## Tham khảo
- Engle (1982), ARCH (Nobel 2003); Bollerslev (1986), GARCH.
- Glosten, Jagannathan & Runkle (1993), GJR-GARCH.
- Tài liệu thư viện `arch`: arch.readthedocs.io
