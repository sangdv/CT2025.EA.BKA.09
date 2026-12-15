# vi-llm: huấn luyện, tinh chỉnh và căn chỉnh mô hình ngôn ngữ lớn tiếng Việt

Mã nguồn huấn luyện, tinh chỉnh và căn chỉnh mô hình ngôn ngữ lớn, đi kèm bộ pretrained của mô hình.
Sản phẩm của Công việc 3.1, Nội dung 3, đề tài CT2025.EA.BKA.09.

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

## Kiểm thử

```bash
pip install -r requirements.txt
python -m pytest -q tests    # 10 ca, chạy trên CPU với mô hình LLaMA tí hon khởi tạo ngẫu nhiên
```

Mô hình chứa trọng số và từ vựng LLaMA-2 nên khi phân phối cần tuân theo Llama 2 Community License.
