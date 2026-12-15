# CT2025.EA.BKA.09: mô hình ngôn ngữ và tiếng nói tiếng Việt cho thiết bị biên

Kho mã nguồn của đề tài cấp Bộ **CT2025.EA.BKA.09**, Đại học Bách khoa Hà Nội. Kho gồm sáu thành phần: tokenizer, mô hình ngôn ngữ lớn, nhận dạng tiếng nói, tổng hợp tiếng nói, suy luận tiếng nói theo luồng và dịch tiếng nói dân tộc thiểu số sang văn bản tiếng Việt.

## 1. Các thành phần

| Thư mục | Chức năng | Công nghệ chính |
|---|---|---|
| [`vi-tokenizer`](vi-tokenizer/README.md) | Làm sạch, khử trùng lặp văn bản; huấn luyện tokenizer tiếng Việt; ghép vào tokenizer LLaMA-2 | SentencePiece BPE, MinHash LSH |
| [`vi-llm`](vi-llm/README.md) | Tiền huấn luyện tiếp tục, tinh chỉnh có giám sát và căn chỉnh mô hình ngôn ngữ lớn | LLaMA-2 7B, LoRA, DPO, DeepSpeed |
| [`viet-asr`](viet-asr/README.md) | Tinh chỉnh, đánh giá và suy luận nhận dạng tiếng nói tiếng Việt | Zipformer (icefall), PhoWhisper |
| [`viet-tts`](viet-tts/README.md) | Chuẩn bị dữ liệu, tinh chỉnh và kiểm tra tổng hợp tiếng nói tiếng Việt | ZipVoice, eSpeak, Vocos |
| [`viet-speech-streaming`](viet-speech-streaming/README.md) | Dịch vụ nhận dạng và tổng hợp tiếng nói theo luồng, có web demo | FastAPI, WebSocket |
| [`minor-sttt-training-and-main-app`](minor-sttt-training-and-main-app/README.md) | Dịch tiếng nói H'Mông, Ba Na, Ê Đê sang văn bản tiếng Việt; ứng dụng chính | PhoWhisper, SeamlessM4T, Gradio |

## 2. Kiến trúc tổng thể

```text
Văn bản tiếng Việt ──> vi-tokenizer ──(tokenizer 45.449 token)──> vi-llm ──> mô hình nền, mô hình chat

Tiếng nói + nhãn ───┬> viet-asr ──(mô hình ASR, infer/)──┐
                    └> viet-tts ──(checkpoint TTS)───────┴> viet-speech-streaming ──> web demo, API

ViEthSpeech ────────> minor-sttt-training-and-main-app ──> ứng dụng web, dòng lệnh, phụ đề .srt
```

Quan hệ giữa các thành phần trong mã nguồn:

* `vi-llm/tokenizer/vi_llama_260615_3/` là bản sao tokenizer do `vi-tokenizer` tạo ra (hai tệp `tokenizer.model` giống hệt nhau).
* `viet-speech-streaming` nạp `infer/inference.py` của `viet-asr`. Dùng mã trong kho này bằng biến `VIETASR_ROOT` (xem README của thành phần).
* `viet-speech-streaming` dùng được checkpoint do `viet-tts` tinh chỉnh qua `--tts-dir` và `--tts-checkpoint`.

Mỗi thành phần có môi trường riêng vì yêu cầu phiên bản thư viện khác nhau.

## 3. Bắt đầu

```bash
git clone https://github.com/sangdv/CT2025.EA.BKA.09.git
cd CT2025.EA.BKA.09/vi-tokenizer      # hoặc thành phần khác
python -m venv .venv && source .venv/bin/activate
```

Sau đó làm theo mục Cài đặt trong README của từng thành phần. Cần GPU NVIDIA để huấn luyện; các bộ kiểm thử đơn vị chạy được trên CPU.

## 4. Mô hình

Tokenizer nằm trong kho. Các mô hình lớn được phát hành tại [Releases](https://github.com/sangdv/CT2025.EA.BKA.09/releases), vì GitHub không nhận tệp trên 100 MiB trong kho Git và giới hạn mỗi tệp đính kèm bản phát hành dưới 2 GiB.

| Mô hình | Thành phần | Vị trí hoặc thẻ phát hành | Trạng thái |
|---|---|---|---|
| Tokenizer tiếng Việt, 20.000 token | `vi-tokenizer` | [`vietnamese_sp_260615_3.model`](vi-tokenizer/pretrained/vietnamese_sp_260615_3.model) | Có trong kho |
| Tokenizer ghép LLaMA-2, 45.449 token | `vi-tokenizer` | [`vi_llama_260615_3`](vi-tokenizer/pretrained/vi_llama_260615_3) | Có trong kho |
| Mô hình nền tiếng Việt 7B | `vi-llm` | `vi-llama2-7b-260615` | Chưa tải lên |
| Mô hình chat tiếng Việt 7B | `vi-llm` | `vi-llama2-7b-chat-260628` | Chưa tải lên |
| ASR Zipformer tinh chỉnh | `viet-asr` | `viet-asr-zipformer` | Chưa tải lên |
| ASR PhoWhisper-medium, small tinh chỉnh | `viet-asr` | `viet-asr-phowhisper` | Chưa tải lên |
| TTS ZipVoice tinh chỉnh | `viet-tts` | `viet-tts-zipvoice` | Chưa tải lên |
| Dịch tiếng nói dân tộc (ba mô hình) | `minor-sttt-training-and-main-app` | `vieth-s2t` | Chưa tải lên |
| Mô hình 0,6B chắt lọc từ Qwen3-4B | Kho riêng [VDistill](https://github.com/anhnda/VDistill) | [`vdistill-0.6b-vi-v1`](https://huggingface.co/anhndbk/vdistill-0.6b-vi-v1) | Có trên Hugging Face |

Mô hình lưu thành một tệp lớn hơn 2 GiB (PhoWhisper-medium 3,06 GB và SeamlessM4T-medium 3,29 GB ở fp32) phải được lưu lại ở bf16 hoặc chia nhỏ trước khi tải lên:

```python
import torch
from transformers import WhisperForConditionalGeneration as M   # hoặc SeamlessM4TForSpeechToText
M.from_pretrained(src, torch_dtype=torch.bfloat16).save_pretrained(dst, max_shard_size="1900MB")
# sao chép thêm các tệp tokenizer và preprocessor_config.json từ src sang dst
```

Tải lên một bản phát hành bằng GitHub CLI, thay tên thẻ và thư mục tương ứng:

```bash
gh release create vi-llama2-7b-260615 checkpoints/vi-llama2-7b-260615/* \
  --repo sangdv/CT2025.EA.BKA.09 --title "vi-llama2-7b-260615"
```

## 5. Kiểm thử

Chạy `python -m pytest -q tests` trong từng thư mục. Kết quả ngày 16/12/2026, Python 3.13, chỉ dùng CPU:

| Thành phần | Kết quả | Phạm vi |
|---|---|---|
| `vi-tokenizer` | 7 đạt, 1 bỏ qua | Chuẩn hoá, làm sạch, khử trùng lặp, huấn luyện, tokenizer phát hành |
| `vi-llm` | 10 đạt | Mã hoá hội thoại, quy trình CPT, SFT, gộp LoRA, DPO trên mô hình tí hon |
| `viet-tts` | 17 đạt | Dữ liệu, chia tập, sinh lệnh huấn luyện, chọn checkpoint |
| `viet-asr` | 17 đạt | Đọc số, chuẩn hoá nhãn, dấu thanh, WER/CER, phân đoạn khi nhận dạng theo luồng |
| `viet-speech-streaming` | 18 đạt | HTTP, WebSocket, PCM, tách câu (dùng mô hình giả lập) |
| `minor-sttt-training-and-main-app` | 9 đạt | Chuẩn hoá văn bản, phân đoạn audio, phụ đề, quản lý mô hình (dùng mô hình giả lập) |

Ca bị bỏ qua cần tệp `tokenizer.model` gốc của LLaMA-2. Đánh giá chất lượng trên tập test (`viet-asr/rescore.py`, `viet-asr/infer/test_inference.py`, `minor-sttt-training-and-main-app/vieth_eval.py`) cần GPU, dữ liệu và checkpoint.

## 6. Giấy phép

`viet-asr`, `viet-tts` và `viet-speech-streaming` có tệp `LICENSE` riêng. Trọng số và dữ liệu bên thứ ba giữ giấy phép gốc, trong đó cần lưu ý:

* Mô hình và tokenizer dẫn xuất từ LLaMA-2 tuân theo Llama 2 Community License.
* Checkpoint `hynt/ZipVoice-Vietnamese-2500h` dùng giấy phép CC-BY-NC-SA-4.0: không dùng cho mục đích thương mại, sản phẩm dẫn xuất phải chia sẻ cùng giấy phép. Đây là checkpoint khởi tạo mặc định của `viet-tts`; checkpoint phát hành của đề tài được tinh chỉnh từ ZipVoice gốc của k2-fsa (huấn luyện trên Emilia), không phải từ checkpoint này.
