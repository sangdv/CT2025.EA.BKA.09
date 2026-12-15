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

Sau đó làm theo mục Cài đặt trong README của từng thành phần. Cần GPU NVIDIA để huấn luyện.

## 4. Mô hình

Tokenizer nằm trong kho. Các mô hình lớn được lưu tại thư mục [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing) của đề tài:

<https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing>

| Mô hình | Thành phần | Vị trí | Trạng thái |
|---|---|---|---|
| Tokenizer tiếng Việt, 20.000 token | `vi-tokenizer` | [`vietnamese_sp_260615_3.model`](vi-tokenizer/pretrained/vietnamese_sp_260615_3.model) | Có trong kho |
| Tokenizer ghép LLaMA-2, 45.449 token | `vi-tokenizer` | [`vi_llama_260615_3`](vi-tokenizer/pretrained/vi_llama_260615_3) | Có trong kho |
| Mô hình nền tiếng Việt 7B | `vi-llm` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing): `vietnamese-llama2-7b.zip` (646,5 MB, dạng adapter) | Đã có |
| Mô hình chat tiếng Việt 7B | `vi-llm` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing) | Đang bổ sung |
| ASR Zipformer tinh chỉnh | `viet-asr` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing): `zipformer-viasr.zip` (243,8 MB) | Đã có |
| ASR PhoWhisper-medium, small tinh chỉnh | `viet-asr` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing) | Đang bổ sung |
| TTS ZipVoice tinh chỉnh | `viet-tts` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing) | Đang bổ sung |
| Dịch tiếng nói dân tộc, PhoWhisper-medium | `minor-sttt-training-and-main-app` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing): `whisper-medium-minor-sttt.zip` (2,64 GB) | Đã có |
| Dịch tiếng nói dân tộc, SeamlessM4T-medium | `minor-sttt-training-and-main-app` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing): `seamless-minor-sttt.zip` (2,85 GB) | Đã có |
| Dịch tiếng nói dân tộc, PhoWhisper-small | `minor-sttt-training-and-main-app` | [Google Drive](https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing) | Đang bổ sung |
| Mô hình 0,6B chắt lọc từ Qwen3-4B | Kho riêng [VDistill](https://github.com/anhnda/VDistill) | [`vdistill-0.6b-vi-v1`](https://huggingface.co/anhndbk/vdistill-0.6b-vi-v1) | Có trên Hugging Face |

Tải tệp `.zip`, giải nén rồi đặt vào thư mục nêu trong README của thành phần tương ứng.

## 5. Giấy phép

Toàn bộ mã nguồn do đề tài phát triển được phát hành theo **giấy phép MIT** (tệp [`LICENSE`](LICENSE) ở gốc kho và trong từng thành phần).

Giấy phép MIT không áp dụng cho các phần sau, các phần này giữ giấy phép gốc:

* Ba tệp trong `viet-asr/zipformer_recipe/` sửa từ icefall: Apache-2.0.
* Mô hình và tokenizer dẫn xuất từ LLaMA-2 tuân theo Llama 2 Community License.
* Trọng số tinh chỉnh từ PhoWhisper theo BSD-3-Clause; trọng số tinh chỉnh từ SeamlessM4T theo CC BY-NC 4.0, chỉ dùng cho mục đích phi thương mại.
* Checkpoint `hynt/ZipVoice-Vietnamese-2500h` dùng giấy phép CC-BY-NC-SA-4.0: không dùng cho mục đích thương mại, sản phẩm dẫn xuất phải chia sẻ cùng giấy phép. Đây là checkpoint khởi tạo mặc định của `viet-tts`; checkpoint phát hành của đề tài được tinh chỉnh từ ZipVoice gốc của k2-fsa (huấn luyện trên Emilia), không phải từ checkpoint này.
