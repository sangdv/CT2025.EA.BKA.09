# ViEth S2T: dịch tiếng nói dân tộc thiểu số sang văn bản tiếng Việt

Mã nguồn huấn luyện, đánh giá và ứng dụng chính dịch trực tiếp tiếng nói **H'Mông, Ba Na, Ê Đê** sang **văn bản tiếng Việt**. Thuộc đề tài CT2025.EA.BKA.09.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/minor-sttt-training-and-main-app>

## 1. Kiến trúc mã nguồn

```text
data/ViEthSpeech/{hmn,bana,ede}
        │
        ▼
prepare_vieth.py ──> data/vieth_splits/{train,validation,test}.json
        │
        ▼
vieth_data.py (nạp dữ liệu, chuẩn hoá nhãn dùng chung)
        ├──> whisper_train/   tinh chỉnh PhoWhisper small, medium
        └──> seamless_train/  tinh chỉnh SeamlessM4T-medium
                    │
                    ├──> vieth_eval.py   BLEU, chrF, WER theo từng ngôn ngữ
                    └──> app/            giao diện web, dòng lệnh, phụ đề
```

| Phần | Chức năng | Tệp |
|---|---|---|
| Dữ liệu | Chia tập theo bản ghi gốc, lọc nhãn lỗi, loại câu dev và test trùng train | `prepare_vieth.py` |
| | Nạp tập theo ngôn ngữ, chuẩn hoá nhãn (NFC, chữ thường, khoảng trắng) | `vieth_data.py` |
| PhoWhisper | Tinh chỉnh, chọn checkpoint theo BLEU dev | `whisper_train/train.py` |
| | Cấu hình chạy cho ViEthSpeech | `whisper_train/train_vieth.sh` |
| SeamlessM4T | Cấu hình dữ liệu, tăng cường, mô hình, huấn luyện | `seamless_train/config.py` |
| | Nạp mẫu, đệm lô | `seamless_train/dataset.py`, `collator.py` |
| | Tăng cường âm thanh và đặc trưng | `seamless_train/augmentation.py` |
| | Dựng mô hình, độ đo, vòng huấn luyện | `seamless_train/model_wrapper.py`, `metrics.py`, `train.py` |
| Đánh giá | Chấm cả hai họ mô hình với cùng một cách chuẩn hoá | `vieth_eval.py` |
| Ứng dụng | Đọc audio, cắt đoạn, quản lý mô hình, suy luận theo lô, sinh SRT | `app/asr_engine.py` |
| | Giao diện web, dòng lệnh, đóng gói | `app/app.py`, `app/cli.py`, `app/Dockerfile` |

Các tệp phụ trợ của những thí nghiệm khác, không thuộc quy trình trên: `load_dataset.py`, `whisper_train/{train.sh,train.orig.py,collect.py,infer_bleu.py,push_data.py}`, `seamless_train/{eval.py,infer.py,infer_single.py}`.

## 2. Cài đặt

```bash
conda create -n vieth python=3.11 -y && conda activate vieth
# cài torch đúng phiên bản CUDA theo https://pytorch.org, sau đó:
pip install -r app/requirements.txt
pip install datasets pyarrow accelerate tensorboard jiwer sacrebleu   # thêm cho huấn luyện và đánh giá
```

Huấn luyện SeamlessM4T cần thêm `pip install praat-parselmouth speechbrain`. Phần tăng cường nhiễu dùng bộ dữ liệu MUSAN.

**Cần sửa trước khi chạy** vì mã còn ghi đường dẫn của máy huấn luyện:

| Tệp | Giá trị cần đổi |
|---|---|
| `whisper_train/train_vieth.sh` | Biến `PY` |
| `seamless_train/train.sh` | Đường dẫn `python` |
| `seamless_train/config.py` | `musan_path` (hoặc đặt `AugmentConfig.enable = False`) |

## 3. Dữ liệu

Giải nén ViEthSpeech thành `data/ViEthSpeech/hmn`, `bana`, `ede` (định dạng `save_to_disk` của Hugging Face `datasets`), rồi chạy:

```bash
python prepare_vieth.py
```

Mỗi bản ghi gốc nằm trọn trong một tập. Mục tiêu là khoảng 1.000 câu test và 500 câu dev cho mỗi ngôn ngữ; số liệu thực tế được in ra khi chạy xong.

## 4. Huấn luyện

```bash
GPU=0 bash whisper_train/train_vieth.sh small
GPU=0 bash whisper_train/train_vieth.sh medium
GPU=0 bash seamless_train/train.sh
SMOKE=1 bash seamless_train/train.sh          # chạy thử với 128 câu
```

| Cấu hình | PhoWhisper-small | PhoWhisper-medium | SeamlessM4T-medium |
|---|---:|---:|---:|
| Số epoch tối đa | 8 | 5 | 50 |
| Kích thước lô x tích luỹ | 16 x 2 | 8 x 4 | 4 x 2 |
| Tốc độ học | 2e-5 | 1e-5 | 1e-5 |

Cả ba dùng bf16 và giữ checkpoint có BLEU dev cao nhất.

## 5. Đánh giá

```bash
python vieth_eval.py --kind whisper  --model whisper_train/outputs_phowhisper_medium_vieth --name phowhisper-medium
python vieth_eval.py --kind whisper  --model whisper_train/outputs_phowhisper_small_vieth  --name phowhisper-small
python vieth_eval.py --kind seamless --model seamless_train/outputs_seamless_medium_vieth  --name seamless-medium
python vieth_eval.py --summary                # tạo results/summary.md
```

Độ đo chính là BLEU và chrF. WER chỉ để tham khảo, vì một câu dịch đúng nghĩa nhưng khác cách diễn đạt vẫn bị tính là lỗi. Thư mục `results/` không được đưa vào kho.

## 6. Ứng dụng

```bash
python app/app.py                             # http://127.0.0.1:7860
python app/cli.py a.wav b.mp3 --out ket_qua
```

Cách dùng API, Docker và các biến môi trường: xem [`app/README.md`](app/README.md).

## 7. Mô hình

Trọng số được lưu tại Google Drive: <https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing>

Sau khi tải về, giải nén vào đúng thư mục hoặc khai báo biến môi trường:

| Mô hình | Tệp trên Google Drive | Thư mục mặc định | Biến môi trường |
|---|---|---|---|
| PhoWhisper-medium | `whisper-medium-minor-sttt.zip` (2,64 GB) | `whisper_train/outputs_phowhisper_medium_vieth` | `VIETH_MODEL_PHOWHISPER_MEDIUM` |
| PhoWhisper-small | Đang bổ sung | `whisper_train/outputs_phowhisper_small_vieth` | `VIETH_MODEL_PHOWHISPER_SMALL` |
| SeamlessM4T-medium | `seamless-minor-sttt.zip` (2,85 GB) | `seamless_train/outputs_seamless_medium_vieth` | `VIETH_MODEL_SEAMLESS_MEDIUM` |

Kết quả là bản dịch máy, cần người kiểm tra trước khi sử dụng chính thức.

## 8. Giấy phép

Mã nguồn phát hành theo **giấy phép MIT** (xem [`LICENSE`](LICENSE)). Trọng số không thuộc phạm vi MIT mà kế thừa giấy phép của mô hình nền: PhoWhisper theo BSD-3-Clause; SeamlessM4T theo CC BY-NC 4.0, chỉ dùng cho mục đích phi thương mại.
