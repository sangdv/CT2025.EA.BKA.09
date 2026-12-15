# VietTTS

**Vietnamese Text-to-Speech Training Pipeline**

VietTTS là bộ mã nguồn huấn luyện và đánh giá mô hình tổng hợp tiếng nói tiếng Việt. Hệ thống triển khai quy trình xử lý dữ liệu âm thanh–văn bản, chuẩn bị đặc trưng, fine-tuning, quản lý checkpoint và tổng hợp tiếng nói kiểm tra. Kiến trúc mô hình sử dụng **ZipVoice** với bộ mã hóa văn bản eSpeak tiếng Việt và đặc trưng âm học Vocos.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/viet-tts>

Checkpoint đã tinh chỉnh: [Releases](https://github.com/sangdv/CT2025.EA.BKA.09/releases), thẻ dự kiến `viet-tts-zipvoice` (**chưa tải lên**).

## 1. Kiến trúc và quy trình xử lý

```text
Dữ liệu âm thanh + transcript tiếng Việt
                  │
                  ▼
          prepare_data.py
    Kiểm tra dữ liệu · Chuẩn hóa văn bản
       Phân chia train/dev · TSV
                  │
                  ▼
        prepare_features.py
      Lhotse manifests · eSpeak (vi)
        Vocos Fbank · 24 kHz
                  │
                  ▼
          train_viettts.py
       ZipVoice fine-tuning · GPU
          Validation · Checkpoint
                  │
           ┌──────┴──────┐
           ▼             ▼
  average_viettts.py  eval_viettts.py
  Checkpoint averaging   Audio synthesis
                            WAV · JSON
```

| Thành phần | Cấu hình |
|---|---|
| Kiến trúc tổng hợp | ZipVoice (flow matching) |
| Ngôn ngữ | Tiếng Việt (`vi`) |
| Bộ mã hóa văn bản | eSpeak (`espeak`) |
| Tần số lấy mẫu | 24.000 Hz |
| Đặc trưng âm học | Vocos Fbank, 100 kênh |
| Định dạng dữ liệu huấn luyện | Lhotse CutSet và TSV |
| Phương pháp huấn luyện | Fine-tuning từ checkpoint khởi tạo |
| Đầu ra | Checkpoint PyTorch, log huấn luyện, WAV kiểm tra |

## 2. Cấu trúc mã nguồn

```text
viet-tts/
├── README.md                  Hướng dẫn kỹ thuật
├── QUICKSTART.md              Các lệnh chạy cơ bản
├── requirements.txt           Phụ thuộc Python
├── setup.sh                   Thiết lập ZipVoice
├── pull_data.py               Tải và lưu OpenViSpeech
├── prepare_data.py            Tạo tập train/dev và TSV
├── prepare_features.py        Tạo manifests, phoneme, Fbank
├── download_model.py          Tải checkpoint khởi tạo
├── check_model.py             Kiểm tra cấu hình và checkpoint
├── train_viettts.py           Fine-tuning
├── average_viettts.py         Trung bình checkpoint
├── eval_viettts.py            Sinh audio kiểm tra
├── doctor.py                  Kiểm tra môi trường
├── run_viettts.sh             Giao diện lệnh theo giai đoạn
├── viettts/                   Các module xử lý và huấn luyện
├── tests/                     Unit tests
└── examples/                  Ví dụ định dạng dữ liệu
```

Trừ `pull_data.py`, các tệp lệnh ở thư mục gốc gọi module tương ứng trong `viettts/`:

| Module | Chức năng |
|---|---|
| `viettts/data.py` | Đọc OpenViSpeech hoặc TSV, lọc mẫu, đổi sang WAV 24 kHz, chia train và dev |
| `viettts/prepare.py` | Tạo manifest, token eSpeak, đặc trưng Vocos; phát hiện TSV đã thay đổi |
| `viettts/download_model.py`, `check_model.py` | Tải checkpoint khởi tạo, kiểm tra cấu hình và nạp trọng số |
| `viettts/train.py` | Kiểm tra đầu vào, dựng và chạy lệnh tinh chỉnh ZipVoice |
| `viettts/average.py` | Trung bình các checkpoint |
| `viettts/eval.py` | Chọn checkpoint, sinh WAV và tệp JSON thông số |
| `viettts/common.py` | Chuẩn hoá văn bản, đọc ghi TSV, môi trường ZipVoice |
| `viettts/doctor.py` | Kiểm tra môi trường |

## 3. Cài đặt

Yêu cầu: Linux, Python 3.11 và GPU NVIDIA cho huấn luyện. Cài PyTorch phù hợp với phiên bản CUDA của máy. Ví dụ dưới đây sử dụng PyTorch 2.8 và CUDA 12.8.

```bash
conda create -n viet_tts python=3.11 -y
conda activate viet_tts
pip install torch==2.8.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash setup.sh
python doctor.py
```

`setup.sh` thiết lập phiên bản ZipVoice đã cố định trong cấu hình dự án tại thư mục `zipvoice_upstream/`. Các lần chạy tiếp theo sử dụng phiên bản đã được thiết lập.

## 4. Chuẩn bị dữ liệu

### 4.1. OpenViSpeech

Chuẩn bị một tập dữ liệu nhỏ để kiểm tra pipeline:

```bash
python prepare_data.py from-hf --limit 400 --dedup-text
```

Hoặc tải dữ liệu về đĩa và xử lý từ bản lưu cục bộ:

```bash
python pull_data.py
python prepare_data.py from-disk --limit 0 --dedup-text
```

Kết quả được ghi vào `data/raw/`, gồm các tệp `train.tsv`, `dev.tsv`, `summary.json` và thư mục WAV 24 kHz. Văn bản được chuẩn hóa Unicode NFC và giữ dấu câu phục vụ mô hình hóa ngữ điệu. Bộ lọc dữ liệu kiểm tra nội dung transcript, thời lượng âm thanh và các bản ghi trùng lặp theo cấu hình.

### 4.2. Dữ liệu TSV có sẵn

Mỗi dòng gồm ba cột, phân tách bằng ký tự TAB, không có header:

```text
utt_0001	Xin chào, đây là hệ thống tổng hợp tiếng nói tiếng Việt.	/data/wavs/utt_0001.wav
utt_0002	VietTTS hỗ trợ huấn luyện trên dữ liệu tiếng Việt.	/data/wavs/utt_0002.wav
```

Có thể dùng định dạng năm cột `id, text, wav_path, start_time, end_time` nếu transcript tương ứng với một đoạn âm thanh. Xem `examples/input_example.tsv`.

```bash
python prepare_data.py from-tsv \
  --input-tsv /data/tts/my_corpus.tsv --dev-ratio 0.1 --dedup-text
```

Chương trình kiểm tra cặp audio–transcript và chia tập train/dev theo seed. Khi có thông tin nhóm nguồn từ tên tệp, các nhóm podcast đủ điều kiện được chia theo nhóm; các mẫu còn lại được phân chia theo hash transcript. Những transcript trùng giữa train và dev được lọc khỏi train.

### 4.3. Trích xuất đặc trưng

```bash
python prepare_features.py --num-jobs 4
```

Quá trình gồm ba bước: tạo Lhotse manifest, chuyển văn bản thành token eSpeak (`lang=vi`) và tính Vocos Fbank ở 24 kHz.

Các manifest đầu ra chính:

```text
data/prepared/manifests/viettts_cuts_train.jsonl.gz
data/prepared/manifests/viettts_cuts_dev.jsonl.gz
data/prepared/fbank/viettts_cuts_train.jsonl.gz
data/prepared/fbank/viettts_cuts_dev.jsonl.gz
```

Nếu thay đổi bộ TSV đầu vào, tạo lại các kết quả trung gian bằng:

```bash
python prepare_features.py --num-jobs 4 --force
```

## 5. Huấn luyện VietTTS

### 5.1. Chuẩn bị mô hình khởi tạo

```bash
python download_model.py
python check_model.py
```

Checkpoint mặc định: [`hynt/ZipVoice-Vietnamese-2500h`](https://huggingface.co/hynt/ZipVoice-Vietnamese-2500h). Thư mục mặc định là `models/zipvoice_vi_base/`, gồm tệp cấu hình, từ vựng và trọng số. Có thể sử dụng thư mục checkpoint khác bằng tham số `--model-dir`.

Chỉ kiểm tra cấu hình và tokenizer:

```bash
python check_model.py --skip-weights
```

### 5.2. Kiểm tra lệnh huấn luyện

```bash
python train_viettts.py --num-iters 3 --dry-run
bash run_viettts.sh smoke
```

### 5.3. Fine-tuning

```bash
python train_viettts.py \
  --num-iters 10000 \
  --learning-rate 1e-4 \
  --batch-duration 200 \
  --save-every 1000 \
  --num-workers 4 \
  --exp-dir runs/viettts_finetune_v1
```

| Tham số | Chức năng |
|---|---|
| `--num-iters` | Tổng số bước tối ưu hóa |
| `--learning-rate` | Tốc độ học ban đầu |
| `--batch-duration` | Tổng thời lượng âm thanh tối đa của một batch, tính bằng giây |
| `--save-every` | Chu kỳ lưu checkpoint |
| `--num-workers` | Số tiến trình nạp dữ liệu |
| `--exp-dir` | Thư mục lưu kết quả |
| `--world-size` | Số GPU huấn luyện |
| `--start-epoch` | Khôi phục huấn luyện từ checkpoint epoch tương ứng |

Để giảm lượng VRAM sử dụng, điều chỉnh `--batch-duration`. Toàn bộ tùy chọn có thể xem bằng `python train_viettts.py --help`.

Trường hợp chỉ chuẩn bị manifest/token và muốn tính đặc trưng trực tiếp trong quá trình huấn luyện:

```bash
python prepare_features.py --until tokens --num-jobs 4
python train_viettts.py --on-the-fly-feats --num-iters 10000
```

### 5.4. Trung bình checkpoint

```bash
python average_viettts.py \
  --exp-dir runs/viettts_finetune_v1 --iter 10000 --avg 2
```

Kết quả tương ứng có tên dạng `iter-10000-avg-2.pt` trong thư mục thí nghiệm.

## 6. Tổng hợp tiếng nói kiểm tra

Sử dụng một đoạn WAV tham chiếu và transcript tương ứng:

```bash
python eval_viettts.py \
  --model-dir runs/viettts_finetune_v1 \
  --checkpoint-name iter-10000-avg-2.pt \
  --prompt-wav /data/reference.wav \
  --prompt-text "Xin chào, rất vui được gặp các bạn." \
  --text "Đây là kết quả tổng hợp tiếng nói tiếng Việt." \
  --output results/viettts_sample.wav
```

Chương trình tạo tệp WAV và tệp JSON chứa thời lượng, tần số lấy mẫu, biên độ đỉnh và thời gian xử lý. Có thể bỏ `--checkpoint-name` để tự chọn checkpoint theo thứ tự ưu tiên được cài đặt trong `viettts/eval.py`.

## 7. Kiểm thử và chẩn đoán

```bash
python -m pytest -q
python -m compileall -q viettts
bash -n run_viettts.sh
python doctor.py
```

Bộ kiểm thử trong `tests/` gồm 17 ca, đều đạt và không cần GPU, kiểm tra các thao tác xử lý dữ liệu, phân chia tập, tạo câu lệnh huấn luyện, lựa chọn checkpoint và định dạng đầu ra. `eval_viettts.py` chỉ xác nhận WAV hợp lệ; chất lượng giọng cần đánh giá riêng, ví dụ MOS hoặc WER qua một mô hình ASR.

## 8. Công nghệ và tài liệu tham khảo

- [ZipVoice](https://github.com/k2-fsa/ZipVoice): kiến trúc mô hình, trainer và các công cụ xử lý đặc trưng.
- [OpenViSpeech](https://huggingface.co/datasets/NamCyan/OpenViSpeech): tập dữ liệu tiếng Việt.
- [ZipVoice-Vietnamese-2500h](https://huggingface.co/hynt/ZipVoice-Vietnamese-2500h): checkpoint khởi tạo tiếng Việt.
- [Lhotse](https://github.com/lhotse-speech/lhotse): biểu diễn dữ liệu và xử lý đặc trưng âm thanh.

Mã nguồn VietTTS được cung cấp theo giấy phép MIT (`LICENSE`). Checkpoint khởi tạo mặc định `hynt/ZipVoice-Vietnamese-2500h` dùng giấy phép CC-BY-NC-SA-4.0, áp dụng cả cho checkpoint tinh chỉnh từ nó: không dùng cho mục đích thương mại. Checkpoint phát hành của đề tài (`viet-tts-zipvoice`) được tinh chỉnh từ ZipVoice gốc của k2-fsa huấn luyện trên Emilia, vì vậy tuân theo điều khoản của mô hình đó và của dữ liệu OpenViSpeech. Thông tin các thành phần phụ thuộc được liệt kê trong `THIRD_PARTY_LICENSES.md`.
