# Chạy nhanh VietSpeech Streaming

Cài một lần (Linux, Python 3.11, CUDA 12.8):

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash setup.sh
python download_tts.py
```

Chạy **ASR và TTS** trên cùng giao diện:

```bash
python run_demo.py --mode both \
  --prompt-wav /data/reference.wav \
  --prompt-text "Nội dung của giọng đọc tham chiếu."
```

Mở `http://127.0.0.1:7860`. Giao diện ASR: micro → văn bản. Giao diện TTS: văn bản → các đoạn âm thanh.

Chạy từng dịch vụ:

```bash
python run_demo.py --mode asr
python run_demo.py --mode tts --prompt-wav /data/reference.wav --prompt-text "Nội dung của giọng đọc tham chiếu."
```

Xem `README.md` để chạy file bằng `run_asr.py` hoặc `run_tts.py` và dùng WebSocket API.
