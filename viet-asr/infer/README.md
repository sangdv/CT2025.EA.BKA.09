# infer: suy luận ASR tiếng Việt, streaming và demo Gradio

Dùng mô hình đã fine-tune ở thư mục gốc để nhận dạng file audio, nhận dạng trực tiếp (streaming)
và chạy demo web. Hỗ trợ Zipformer (mô hình chính, 68,6M tham số) và PhoWhisper.

| File | Nội dung |
|---|---|
| `export_zipformer.py` | Gộp checkpoint Zipformer đã train thành một thư mục mô hình |
| `inference.py` | `ZipformerASR`, `WhisperASR`, `StreamingRecognizer`, `transcribe_long` |
| `transcribe.py` | Nhận dạng file bằng dòng lệnh (offline hoặc streaming) |
| `app.py` | Demo Gradio: micro streaming và nhận dạng file |
| `test_inference.py` | Đo WER offline và streaming trên split dev/test |

Các lệnh dưới đây chạy từ **thư mục gốc của repo**.

## 1. Cài đặt

Dùng môi trường của thư mục gốc (README chính, mục 1), cài thêm Gradio:

```bash
pip install -r infer/requirements.txt "huggingface_hub<1.0"
```

Zipformer cần mã icefall: `./icefall` ở thư mục gốc, hoặc đặt `ICEFALL_DIR=/đường/dẫn/icefall`.
Suy luận không cần dữ liệu huấn luyện.

## 2. Xuất mô hình Zipformer

Lấy trung bình tham số epoch 3–4 (cấu hình tốt nhất khi decode) và ghi ra một thư mục:

```bash
python infer/export_zipformer.py --exp-dir zipformer_recipe/exp_ft --epoch 4 --avg 2 \
    --lang-dir pretrained/zipformer_vi/lang --out-dir models/zipformer-vi
# -> models/zipformer-vi/{model.pt, bpe.model, tokens.txt}
```

PhoWhisper dùng trực tiếp thư mục fine-tune (`exp/phowhisper-medium-ft`) hoặc tên trên Hugging Face.

## 3. Dòng lệnh

```bash
# Offline: file dài được tự cắt theo khoảng lặng; nhận wav/flac/mp3, mọi tần số lấy mẫu
python infer/transcribe.py --model models/zipformer-vi audio.wav
python infer/transcribe.py --model models/zipformer-vi --timestamps --decoding greedy_search a.wav b.mp3
python infer/transcribe.py --model exp/phowhisper-medium-ft audio.wav

# Streaming: đẩy file vào theo chunk 320 ms, in kết quả tạm thời (…) và kết quả chốt
python infer/transcribe.py --model models/zipformer-vi --stream --realtime audio.wav
python infer/transcribe.py --model models/zipformer-vi --stream --device cpu audio.wav
```

Tuỳ chọn chính: `--device cuda|cpu`, `--decoding modified_beam_search|greedy_search`, `--beam 4`,
`--chunk 0.32`, `--partial-every 0.5`, `--min-silence 0.5`.

## 4. Demo Gradio

```bash
python infer/app.py --zipformer models/zipformer-vi                                   # http://127.0.0.1:7860
python infer/app.py --zipformer models/zipformer-vi --whisper exp/phowhisper-medium-ft --share
```

- **Streaming (micro):** nói vào micro. Dòng `…` là kết quả tạm thời, các dòng có mốc thời gian là kết quả đã chốt.
- **Nhận dạng file:** tải lên hoặc ghi âm, chọn mô hình và cách giải mã, xem văn bản theo từng đoạn và RTF.

Trình duyệt chỉ cho dùng micro trên `localhost` hoặc HTTPS. Khi chạy trên máy chủ, dùng
`ssh -L 7860:localhost:7860 <máy chủ>` hoặc `--share`.

## 5. Dùng trong Python

```python
import sys; sys.path.insert(0, "infer")
from inference import ZipformerASR, StreamingRecognizer, load_audio, transcribe_long

asr = ZipformerASR("models/zipformer-vi", device="cuda")          # hoặc "cpu"
print(asr.transcribe_batch([load_audio("a.wav")]))                 # câu ngắn (≤ 15 s), theo batch
for seg in transcribe_long(asr, load_audio("dai.wav")):            # audio dài
    print(seg.start, seg.end, seg.text)

s = StreamingRecognizer(asr)                                        # streaming
for chunk in nguon_audio():                                         # float32, 16 kHz, độ dài bất kỳ
    for ev in s.accept(chunk):
        print(ev.kind, ev.segment.text)                             # "partial" hoặc "final"
s.flush()
```

Output của Zipformer là chữ thường, không dấu câu, số viết bằng chữ (giống nhãn huấn luyện).

## 6. Cách streaming hoạt động

Mô hình đã fine-tune là **non-causal** (nhìn cả câu), nên streaming được làm theo đoạn:

1. VAD năng lượng (khung 20 ms, ngưỡng = nền ồn + 6 dB) tìm khoảng lặng.
2. Khi người nói ngừng ≥ 0,5 s, đoạn vừa nói được giải mã bằng beam search → **kết quả chốt**.
   Đoạn dài quá 15 s được cắt tại khung yên nhất.
3. Trong lúc nói, đoạn hiện tại được giải mã lại bằng greedy mỗi 0,5 s → **kết quả tạm thời**.

Kết quả chốt có sau khi ngừng nói khoảng 0,5 s; kết quả tạm thời cập nhật mỗi 0,5 s. Muốn streaming
từng chunk với độ trễ thấp hơn, cần fine-tune biến thể causal (`--causal 1` trong `finetune.py`).

## 7. Kiểm tra với checkpoint đã train

```bash
python infer/test_inference.py --model models/zipformer-vi --split test --stream-minutes 90
```

Phần streaming ghép liên tiếp các câu của từng tập podcast thành audio dài, đẩy vào theo chunk 320 ms,
rồi so với nhận dạng offline từng câu trên cùng audio. Kết quả (Zipformer epoch 3–4, GPU RTX PRO 6000):

| Chế độ | Dữ liệu | WER | CER | RTF |
|---|---|---:|---:|---:|
| Offline, greedy | test, 2.000 câu | 5,99 | 4,00 | 0,0004 |
| Offline, beam 4 | test, 2.000 câu | 5,87 | 3,93 | 0,0023 |
| Streaming | test, 100 phút podcast liên tục | 5,51 | 3,61 | 0,046 |
| Offline, cùng audio | | 5,18 | 3,44 | |
| Streaming | dev, 122 phút podcast liên tục | 4,98 | 3,52 | 0,045 |
| Offline, cùng audio | | 4,17 | 2,89 | |

- Kết quả offline khớp với `zipformer_recipe/decode.py` (5,98 / 5,86).
- Streaming kém offline 0,3–0,8 WER, chủ yếu do VAD cắt đoạn ở vị trí khác ranh giới câu gốc.
- Streaming thời gian thực trên CPU có RTF ≈ 0,38, vẫn kịp thời gian thực.
