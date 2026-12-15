# VietTTS — Quick Start

Các lệnh dưới đây thực hiện pipeline huấn luyện VietTTS trên Linux với GPU NVIDIA. Chạy trong thư mục gốc của dự án.

## 1. Cài đặt

```bash
conda create -n viet_tts python=3.11 -y
conda activate viet_tts
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash setup.sh
```

## 2. Chuẩn bị dữ liệu và đặc trưng

```bash
python prepare_data.py from-hf --limit 400 --dedup-text
python prepare_features.py --num-jobs 4
```

## 3. Khởi tạo và kiểm tra mô hình

```bash
python download_model.py
python check_model.py
```

## 4. Huấn luyện

```bash
bash run_viettts.sh smoke
python train_viettts.py --num-iters 10000 \
  --learning-rate 1e-4 --batch-duration 200 \
  --save-every 1000 --num-workers 4 \
  --exp-dir runs/viettts_finetune_v1
```

## 5. Đánh giá đầu ra

```bash
python eval_viettts.py \
  --model-dir runs/viettts_finetune_v1 \
  --prompt-wav /data/reference.wav \
  --prompt-text "Xin chào." \
  --text "Đây là câu thử nghiệm tiếng Việt." \
  --output results/sample.wav
```

Các tùy chọn khác được mô tả trong `README.md` và trợ giúp `--help` của từng lệnh.
