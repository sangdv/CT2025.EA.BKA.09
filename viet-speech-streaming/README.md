# VietSpeech · Streaming ASR và Streaming TTS tiếng Việt

VietSpeech cung cấp hai giao diện suy luận tiếng nói tiếng Việt theo luồng:

- **Streaming ASR**: âm thanh từ micro hoặc tệp WAV → văn bản tạm thời (`partial`) và văn bản hoàn chỉnh (`final`). Sử dụng `StreamingRecognizer` trong [VietASR](https://github.com/NamCyan/VietASR).
- **Streaming TTS**: nhận các phần văn bản tăng dần → tách câu/đoạn → tổng hợp tiếng nói tiếng Việt bằng [ZipVoice](https://github.com/k2-fsa/ZipVoice) → gửi từng đoạn PCM16 24 kHz ngay khi sinh xong.

Hai dịch vụ ASR và TTS có đầu vào, đầu ra và phiên xử lý riêng. Luồng ASR nhận audio liên tục, cập nhật kết quả tạm thời và chốt văn bản theo khoảng lặng; luồng TTS nhận các mảnh văn bản, xác định ranh giới câu hoặc đoạn, sau đó tổng hợp và phát âm thanh theo thứ tự.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/viet-speech-streaming>

Mô hình: dùng checkpoint của [`viet-asr`](../viet-asr/README.md) và [`viet-tts`](../viet-tts/README.md), hoặc các checkpoint mặc định ở mục 5.

## 1. Kiến trúc mã nguồn

```text
viet-speech-streaming/
├── run_demo.py              Web demo cho ASR và TTS
├── run_asr.py               Tệp âm thanh → văn bản (streaming theo đoạn)
├── run_tts.py               Văn bản → WAV (tổng hợp từng đoạn)
├── setup.sh                 Chuẩn bị VietASR, ZipVoice; icefall tùy chọn
├── download_tts.py          Tải cấu hình và checkpoint tiếng Việt
├── check_setup.py           Kiểm tra tệp mô hình, mã nguồn và thư viện
├── viet_speech/
│   ├── asr.py               Giao diện StreamingRecognizer của VietASR
│   ├── tts.py               Nạp ZipVoice một lần và tổng hợp từng đoạn
│   ├── text_stream.py       Nhận text fragment, tách câu/đoạn
│   ├── server.py            /ws/asr và /ws/tts
│   ├── audio.py             PCM16 và WAV
│   └── config.py            Cấu hình mô hình
├── web/index.html           Giao diện ASR và TTS
└── tests/                  Kiểm thử API, luồng dữ liệu và giao thức
```

## 2. Cài đặt

Ví dụ Linux, Python 3.11 với GPU CUDA 12.8:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash setup.sh
python download_tts.py
python check_setup.py
```

`setup.sh` tự tải các phiên bản mã nguồn phụ thuộc được cố định tại `SOURCE_VERSIONS.md`, không yêu cầu thao tác thủ công. Nếu chỉ chạy ASR, dùng `bash setup.sh --asr-only`. Nếu chỉ chạy TTS, dùng `bash setup.sh --tts-only`. Có thể dùng mã nguồn đã có bằng biến `VIETASR_ROOT`, `ZIPVOICE_ROOT`, `ICEFALL_DIR`.

Để dùng mã ASR có sẵn trong kho này thay vì tải VietASR, đặt biến trước khi chạy `setup.sh` và các lệnh ở mục 3, 4:

```bash
export VIETASR_ROOT="$PWD/../viet-asr"
```

Tải checkpoint TTS chỉ cần làm một lần. Nếu đã có checkpoint VietTTS, có thể chỉ định thư mục mô hình bằng `--tts-dir` và bỏ qua bước tải checkpoint.

## 3. Chạy web demo

**Chạy ASR và TTS trên cùng giao diện:**

```bash
python run_demo.py --mode both \
  --prompt-wav /data/reference.wav \
  --prompt-text "Nội dung chính xác của âm thanh tham chiếu."
```

Mở `http://127.0.0.1:7860`. Giao diện **ASR** nhận âm thanh từ micro và cập nhật văn bản theo thời gian. Giao diện **TTS** nhận văn bản nhập vào, tổng hợp và phát các đoạn âm thanh.

**Chạy ASR:**

```bash
python run_demo.py --mode asr
```

**Chạy TTS:**

```bash
python run_demo.py --mode tts \
  --prompt-wav /data/reference.wav \
  --prompt-text "Nội dung chính xác của âm thanh tham chiếu."
```

Tham số `--prompt-wav` là mẫu tiếng Việt ngắn, `--prompt-text` là phiên âm chính xác của mẫu. Tùy chọn `--device auto|cpu|cuda`, `--num-step 16`, `--tts-max-chars 160`, `--min-silence 0.5`, `--partial-every 0.5`.

## 4. Chạy độc lập bằng CLI

**ASR** từ tệp âm thanh (xuất JSON có mốc thời gian và TXT transcript):

```bash
python run_asr.py --input /data/input.wav --output outputs/asr.json
```

**TTS** từ văn bản (xuất WAV và JSON mô tả các đoạn):

```bash
python run_tts.py \
  --text "Xin chào! Đây là hệ thống tổng hợp tiếng nói tiếng Việt." \
  --prompt-wav /data/reference.wav \
  --prompt-text "Nội dung chính xác của âm thanh tham chiếu." \
  --output outputs/tts.wav
```

Có thể thay `--text` bằng `--text-file /data/input.txt` (UTF-8).

## 5. Checkpoint sử dụng

ASR mặc định sử dụng `vinai/PhoWhisper-small`, được nạp thông qua adapter của VietASR. Nếu sử dụng checkpoint Zipformer đã fine-tune, trước hết xuất checkpoint bằng `infer/export_zipformer.py` của VietASR thành một thư mục chứa `model.pt`, `bpe.model`, `tokens.txt`, sau đó:

```bash
bash setup.sh --with-icefall
# Cài k2 khớp với torch/CUDA; ví dụ cho torch 2.8 / CUDA 12.8:
pip install k2==1.24.4.dev20260625+cuda12.8.torch2.8.0 -f https://k2-fsa.github.io/k2/cuda.html
python run_demo.py --mode asr --asr-model /data/models/zipformer-vi
```

TTS mặc định lấy checkpoint tiếng Việt từ `download_tts.py`. Để dùng checkpoint VietTTS đã fine-tune, đặt `model.json` và `tokens.txt` tương ứng trong thư mục mô hình và chọn tệp trọng số bằng đường dẫn tuyệt đối:

```bash
python run_demo.py --mode tts \
  --tts-dir /data/viettts/models/zipvoice_vi_base \
  --tts-checkpoint /data/viettts/runs/experiment/iter-10000-avg-2.pt \
  --prompt-wav /data/reference.wav \
  --prompt-text "Nội dung chính xác của âm thanh tham chiếu."
```

## 6. API streaming

| API | Đầu vào | Đầu ra |
|---|---|---|
| `WS /ws/asr` | Frame nhị phân PCM16 mono 16 kHz | JSON `asr_partial`, `asr_final` |
| `WS /ws/tts` | JSON nhiều lần `{"type":"text","text":"..."}` | JSON `tts_segment` + frame nhị phân âm thanh 24 kHz |
| `POST /api/tts` | `{"text":"..."}` | WAV tổng hợp đầy đủ (HTTP) |
| `GET /api/health` | — | Trạng thái từng dịch vụ |

**ASR:** client gửi âm thanh thành frame, gửi `{"type":"stop"}` để chốt đoạn còn lại và nhận `{"type":"done"}`. Kết quả ASR được trả về dưới dạng thông điệp JSON.

**TTS:** client gửi nhiều fragment `{"type":"text","text":"Xin "}`, `{"type":"text","text":"chào. Hôm nay đẹp trời!"}`. Khi thấy dấu kết câu hoặc văn bản vượt giới hạn, server đưa đoạn đã hoàn chỉnh vào hàng đợi TTS mà **không cần chờ** các fragment sau. Sau khi gửi hết text, client gửi `{"type":"flush"}` để tổng hợp phần còn lại và nhận `{"type":"done"}` khi mọi đoạn hoàn tất. Các đoạn âm thanh được trả về theo đúng thứ tự đầu vào.

Gói audio nhị phân trả từ WebSocket TTS: header 16 byte (`TTS1` [4 byte], `seq`, `sample_rate`, `sample_count` — ba số `uint32` little-endian), tiếp theo là `sample_count` mẫu PCM16. Ví dụ `web/index.html` có mã nhận và phát từng gói liên tiếp.

## 7. Kiểm thử

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m compileall -q viet_speech run_demo.py run_asr.py run_tts.py
```

Bộ kiểm thử gồm 18 ca, đều đạt trên CPU. Bộ này sử dụng các mô hình thay thế (mock) để kiểm tra giao thức HTTP/WebSocket, định dạng PCM, phân đoạn văn bản, thứ tự âm thanh và cơ chế khởi tạo dịch vụ. Kiểm thử suy luận với checkpoint thực tế được thực hiện trong môi trường có cài đặt các mô hình tương ứng.
