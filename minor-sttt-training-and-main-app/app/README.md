# ViEth Speech-to-Text: giọng nói tiếng dân tộc → văn bản tiếng Việt

Ứng dụng web (Gradio) và công cụ dòng lệnh dịch giọng nói **tiếng H'Mông, Ba Na, Ê Đê** thành
**văn bản tiếng Việt**, dùng các mô hình đã fine-tune trên bộ dữ liệu ViEthSpeech:

| Tên trong ứng dụng | Họ mô hình | Thư mục trọng số mặc định |
|---|---|---|
| PhoWhisper-medium (khuyến nghị) | Whisper | `whisper_train/outputs_phowhisper_medium_vieth` |
| PhoWhisper-small (nhẹ, nhanh) | Whisper | `whisper_train/outputs_phowhisper_small_vieth` |
| SeamlessM4T-medium (thử nghiệm) | SeamlessM4T | `seamless_train/outputs_seamless_medium_vieth` |

## Cài đặt

```bash
conda create -n vieth-app python=3.11 -y && conda activate vieth-app
# GPU NVIDIA: cài torch theo https://pytorch.org trước (ví dụ CUDA 12.x), sau đó:
pip install -r app/requirements.txt
```

Audio mp3/m4a/mp4 cần `ffmpeg` trong PATH (`apt install ffmpeg` hoặc `brew install ffmpeg`).

Đổi đường dẫn trọng số (thư mục cục bộ hoặc model id trên HuggingFace Hub) bằng biến môi trường:

```bash
export VIETH_MODEL_PHOWHISPER_MEDIUM=/data/models/phowhisper-medium-vieth
export VIETH_MODEL_PHOWHISPER_SMALL=/data/models/phowhisper-small-vieth
export VIETH_MODEL_SEAMLESS_MEDIUM=/data/models/seamless-medium-vieth
```

## Chạy giao diện web

```bash
python app/app.py                                  # http://127.0.0.1:7860
python app/app.py --host 0.0.0.0 --port 7860 --device cuda --preload
python app/app.py --share                          # link công khai tạm thời (72 giờ)
```

Các bước: tải lên hoặc ghi âm audio → chọn mô hình → bấm **Chuyển thành văn bản** →
xem văn bản, bảng các đoạn có mốc thời gian, tải file `.txt` và `.srt`.

## Dòng lệnh

```bash
python app/cli.py --list-models
python app/cli.py a.wav b.mp3 --model "PhoWhisper-medium (khuyến nghị)" --out ket_qua --beams 4
```

## Gọi qua API (Python)

```python
from gradio_client import Client, handle_file
c = Client("http://127.0.0.1:7860/")
text, segments, files, info = c.predict(
    handle_file("mau.wav"), "PhoWhisper-medium (khuyến nghị)", "Ê Đê",
    1, 20, 1.0, 0, True, api_name="/_run")
print(text)
```

## Docker (GPU)

```bash
docker build -t vieth-app -f app/Dockerfile .
docker run --gpus all -p 7860:7860 -v $PWD/whisper_train:/srv/whisper_train \
    -v $PWD/seamless_train:/srv/seamless_train vieth-app
```

## Cấu trúc

- `asr_engine.py`: đọc audio, phân đoạn (Silero VAD hoặc VAD năng lượng), nạp/cache mô hình, suy luận theo lô, sinh SRT.
- `app.py`: giao diện Gradio.
- `cli.py`: dòng lệnh xử lý hàng loạt.

Kết quả là bản dịch máy, cần người kiểm tra trước khi sử dụng chính thức.
