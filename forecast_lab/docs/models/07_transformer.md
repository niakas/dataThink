# 07. Transformer cho chuỗi thời gian

Mã: `forecast_lab/models/deep.py::TransformerModel` · Tên: `transformer`

## Cơ chế attention
Thay vì đọc tuần tự như LSTM, Transformer cho mỗi phiên "nhìn" trực tiếp mọi phiên khác trong cửa sổ và tự học nên chú ý phiên nào:
$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
- $Q, K, V$ là các phép chiếu tuyến tính của chuỗi đầu vào.
- **Multi-head**: nhiều "đầu" attention song song, mỗi đầu học một kiểu quan hệ (vd đầu 1 chú ý phiên biến động mạnh, đầu 2 chú ý phiên gần nhất).
- **Positional embedding**: attention không biết thứ tự, nên cộng thêm vector vị trí (dự án dùng vector học được).

## Cài đặt trong dự án
Cửa sổ 30 phiên × feature → Linear(d=32) + vị trí → 2 lớp TransformerEncoder (4 đầu, dropout 0,2) → lấy token cuối → Linear → $\hat y$. Huấn luyện giống LSTM (Huber, AdamW, early stopping).

## Các kiến trúc trong ngành / nghiên cứu
| Mô hình | Ý tưởng | Thư viện |
|---|---|---|
| **Temporal Fusion Transformer** (Google, 2021) | Chọn biến + attention + khoảng tin cậy, dễ giải thích | `pytorch-forecasting` |
| **PatchTST** (2023) | Cắt chuỗi thành "miếng" như ViT, mỗi biến xử lý riêng | `neuralforecast` |
| **Informer / Autoformer** | Attention hiệu quả cho chuỗi rất dài | `neuralforecast` |
| **Foundation models** (TimesFM của Google, Chronos của Amazon, Moirai) | Huấn luyện trước trên hàng tỷ điểm chuỗi thời gian, dự báo zero-shot | `timesfm`, `chronos-forecasting` |

## Thực tế
- Nghiên cứu "Are Transformers Effective for Time Series Forecasting?" (Zeng et al. 2023) cho thấy một **mô hình tuyến tính đơn giản (DLinear) thường thắng** nhiều Transformer trên các bộ dữ liệu chuẩn.
- Với lợi suất tài chính, Transformer cần **rất nhiều dữ liệu** (nhiều mã, dữ liệu trong ngày, tin tức). Trên một mã dữ liệu ngày, đừng kỳ vọng thắng Ridge/LightGBM.
- Nơi Transformer thực sự mạnh trong tài chính: **NLP** (đọc tin tức, báo cáo tài chính, transcript họp cổ đông) để tạo feature cảm xúc (sentiment).

## Tham khảo
- Vaswani et al. (2017), *Attention Is All You Need*.
- Lim et al. (2021), *Temporal Fusion Transformers*.
- Nie et al. (2023), *PatchTST*; Zeng et al. (2023), *DLinear*.
- Ansari et al. (2024), *Chronos*; Das et al. (2024), *TimesFM*.
