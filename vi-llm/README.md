# vi-llm: huấn luyện, tinh chỉnh và căn chỉnh mô hình ngôn ngữ lớn tiếng Việt

Mã nguồn huấn luyện, tinh chỉnh và căn chỉnh mô hình ngôn ngữ lớn, đi kèm bộ pretrained của mô hình.
Sản phẩm của Công việc 3.1, Nội dung 3, đề tài CT2025.EA.BKA.09.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/vi-llm>

## Quy trình

| Giai đoạn | Lệnh | Cấu hình | Kết quả |
|---|---|---|---|
| Tiền huấn luyện tiếp tục (CPT) | `python -m villm pt` | `configs/pt_260615.yaml` | `vi-llama2-7b-260615` |
| Tinh chỉnh có giám sát (SFT) | `python -m villm sft` | `configs/sft_260628.yaml` | `vi-llama2-7b-chat-260628` |
| Căn chỉnh theo ưu tiên (DPO) | `python -m villm dpo` | `configs/dpo_example.yaml` | mô hình chat đã căn chỉnh |
| Gộp LoRA | `python -m villm merge` | | mô hình hoàn chỉnh (safetensors) |
| Đánh giá | `python -m villm ppl`, `python -m villm mcq` | | perplexity, độ chính xác trắc nghiệm |

Chạy nhiều GPU: `bash scripts/run_pt.sh`, `bash scripts/run_sft.sh`, `bash scripts/run_dpo.sh`.
Ghi đè cấu hình: `python -m villm sft --config configs/sft_260628.yaml --set train.learning_rate=5e-5`.

## Kiến trúc mã nguồn

| Phần | Chức năng | Tệp |
|---|---|---|
| Giao diện | Các lệnh `pt`, `sft`, `dpo`, `merge`, `chat`, `ppl`, `mcq`, `mt2inst`, `clean` | `villm/cli.py` |
| Huấn luyện | Đọc cấu hình YAML, chạy ba giai đoạn CPT, SFT, DPO | `villm/train.py` |
| Dữ liệu | Ghép khối cho CPT, mã hoá hội thoại và che nhãn cho SFT, dữ liệu ưu tiên cho DPO | `villm/data.py` |
| | Tạo, làm sạch và tách dữ liệu chỉ dẫn | `villm/instructions.py` |
| | Mẫu hội thoại dùng chung cho huấn luyện và suy luận | `villm/prompts.py` |
| Mô hình | Nạp tokenizer và mô hình, mở rộng từ vựng, gắn LoRA | `villm/modeling.py` |
| | Gộp LoRA, nhúng và lớp đầu ra vào mô hình nền | `villm/merge.py` |
| Sử dụng | Sinh câu trả lời | `villm/infer.py` |
| | Perplexity, trắc nghiệm kiểu VMLU | `villm/evaluate.py` |
| Cấu hình | Tham số từng giai đoạn, DeepSpeed ZeRO-2 | `configs/` |

## Mô hình

| Mô hình | Tên phiên bản | Tệp trên Google Drive |
|---|---|---|
| Mô hình nền, sau CPT | `vi-llama2-7b-260615` | `vietnamese-llama2-7b.zip` (646,5 MB, dạng adapter) |
| Mô hình chat, sau SFT | `vi-llama2-7b-chat-260628` | Đang bổ sung |

Nơi lưu mô hình: <https://drive.google.com/drive/folders/1szPo546KjpBFbpXp64mCgaBh-x0q3N6G?usp=sharing>

Mô hình nền được phát hành ở dạng adapter (LoRA, ma trận nhúng và lớp đầu ra). Giải nén vào `checkpoints/vi-llama2-7b-260615-lora/`, sau đó gộp với LLaMA-2 7B để được mô hình hoàn chỉnh (khoảng 13,7 GB ở bfloat16):

```bash
python -m villm merge --base meta-llama/Llama-2-7b-hf \
  --adapter checkpoints/vi-llama2-7b-260615-lora --output checkpoints/vi-llama2-7b-260615
```

Thư mục adapter cần có `tokenizer.model` của tokenizer 45.449 token; nếu thiếu, sao chép các tệp từ `tokenizer/vi_llama_260615_3/` vào trước khi gộp.

## Dữ liệu

* CPT: tệp `.txt` (mỗi dòng một văn bản), `.jsonl` (trường `text`) hoặc thư mục `datasets`.
* SFT: `.jsonl` theo một trong ba định dạng (có thể trộn): Alpaca `{instruction, input, output}`,
  ShareGPT `{conversations: [{from, value}]}`, `{messages: [{role, content}]}`.
* DPO: `.jsonl` `{prompt, chosen, rejected}` hoặc `{messages, chosen, rejected}`.
* Công cụ tạo dữ liệu chỉ dẫn: `python -m villm mt2inst` (cặp câu song ngữ thành chỉ dẫn dịch),
  `python -m villm clean` (làm sạch dữ liệu kiểu Alpaca, tách tập kiểm định).

## Sử dụng mô hình

```python
from transformers import AutoModelForCausalLM
from villm.modeling import load_tokenizer
from villm.infer import chat
tok = load_tokenizer("checkpoints/vi-llama2-7b-chat-260628")
model = AutoModelForCausalLM.from_pretrained("checkpoints/vi-llama2-7b-chat-260628", torch_dtype="auto", device_map="auto")
print(chat(model, tok, [{"role": "user", "content": "Giới thiệu về Đại học Bách khoa Hà Nội."}]))
```

## Giấy phép

Mã nguồn phát hành theo **giấy phép MIT** (xem [`LICENSE`](LICENSE)). Mô hình và tokenizer chứa trọng số, từ vựng LLaMA-2 nên không thuộc phạm vi MIT; khi phân phối cần tuân theo Llama 2 Community License.
