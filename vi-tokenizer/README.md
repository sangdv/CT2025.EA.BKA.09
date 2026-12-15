# vi-tokenizer: tokenizer tiếng Việt cho mô hình ngôn ngữ lớn

Mã nguồn huấn luyện tokenizer cho tiếng Việt, đi kèm bộ pretrained tokenizer.
Sản phẩm của Công việc 3.1, Nội dung 3, đề tài CT2025.EA.BKA.09.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/vi-tokenizer>

## Bộ pretrained tokenizer (phát hành 260615_3)

| Tệp | Mô tả |
|---|---|
| `pretrained/vietnamese_sp_260615_3.model`, `.vocab` | Tokenizer tiếng Việt SentencePiece BPE, 20.000 token |
| `pretrained/vi_llama_260615_3/sp/vietnamese_llama.model` | Tokenizer ghép với LLaMA-2, 45.449 token |
| `pretrained/vi_llama_260615_3/hf/` | Tokenizer ghép dạng Hugging Face (`LlamaTokenizer`) |
| `pretrained/experimental/` | Các bản thử nghiệm 260605, 260615_1, 260615_2 |

```python
import sentencepiece as spm, unicodedata
sp = spm.SentencePieceProcessor(model_file="pretrained/vi_llama_260615_3/sp/vietnamese_llama.model")
text = unicodedata.normalize("NFC", "Mô hình ngôn ngữ lớn tiếng Việt")   # BẮT BUỘC chuẩn hoá NFC
print(sp.encode(text, out_type=str))

from transformers import LlamaTokenizer          # dùng bản SentencePiece, không dùng bản "fast"
tok = LlamaTokenizer.from_pretrained("pretrained/vi_llama_260615_3/hf")
```

## Cài đặt

```bash
pip install -r requirements.txt
python -m pytest -q tests        # đặt LLAMA2_TOKENIZER=<đường dẫn tokenizer.model> để chạy thêm kiểm thử ghép
```

## Quy trình

```bash
python -m vitok clean    --name news --kind news --input "raw/news/*.parquet" --output data/clean/news.jsonl
python -m vitok dedup    --inputs data/clean/*.jsonl --output data/dedup/all_vi.jsonl --threshold 0.8
python -m vitok export   --inputs data/dedup/all_vi.jsonl --output data/all_dedup_vi.txt
python -m vitok train    --config configs/vietnamese_sp_260615_3.json --input data/all_dedup_vi.txt
python -m vitok merge    --base <Llama-2-7b-hf>/tokenizer.model --vi pretrained/vietnamese_sp_260615_3.model \
                         --output pretrained/vi_llama_260615_3
python -m vitok evaluate --models vi=pretrained/vietnamese_sp_260615_3.model --data vtb=eval/vtb.txt
```

`scripts/run_pipeline.sh` chạy toàn bộ quy trình cho bản phát hành. Các loại nguồn hỗ trợ
(`--kind`): `news` (tiêu đề, sapo, thân bài HTML), `wiki` (JSON của WikiExtractor), `book`,
`law` (tiêu đề, nội dung), `stock` (tin chứng khoán), `plain` (văn bản thuần, ví dụ CulturaX).
Định dạng đầu vào: `.jsonl`, `.json`, `.parquet`, `.txt`.

## Dữ liệu

Bản phát hành được huấn luyện trên khoảng 104 GB văn bản tiếng Việt đã làm sạch và khử trùng lặp
(tin tức, CulturaX-vi, sách, văn bản pháp luật, tin chứng khoán, Wikipedia tiếng Việt).
Dữ liệu thô không kèm trong kho mã; tải từ nguồn gốc theo điều khoản của từng nguồn.
Tokenizer ghép chứa nguyên từ vựng LLaMA-2 nên khi phân phối cần tuân theo giấy phép Llama 2 Community License.

## Kiến trúc mã nguồn

```text
dữ liệu thô ─> clean ─> dedup ─> export ─> train ─> merge ─> evaluate
              cleaners  dedup    corpus    train    merge    evaluate
              textnorm, corpus
```

Mỗi bước là một lệnh con của `vitok/cli.py`, đọc tệp của bước trước và ghi tệp cho bước sau nên có thể chạy lại từng bước.

| Mô-đun | Chức năng |
|---|---|
| `vitok/textnorm.py` | NFC, bỏ ký tự điều khiển, gộp khoảng trắng, chuẩn hoá dấu câu |
| `vitok/cleaners.py` | Làm sạch theo nguồn |
| `vitok/corpus.py` | Đọc dữ liệu nhiều định dạng, làm sạch, xuất văn bản thuần |
| `vitok/dedup.py` | Khử trùng lặp MinHash LSH |
| `vitok/train.py` | Cấu hình và huấn luyện SentencePiece |
| `vitok/merge.py` | Ghép từ vựng vào tokenizer mô hình nền, xuất dạng SP và HF |
| `vitok/evaluate.py` | Các chỉ số đánh giá tokenizer |
| `vitok/cli.py` | Giao diện dòng lệnh |
| `configs/vietnamese_sp_260615_3.json` | Cấu hình huấn luyện của bản phát hành |
| `scripts/run_pipeline.sh` | Chạy toàn bộ quy trình |

## Kiểm thử và đánh giá

`tests/test_vitok.py` có 8 ca: chuẩn hoá NFC, dấu câu, làm sạch theo nguồn, khử trùng lặp, tính lặp lại của huấn luyện, tokenizer phát hành, tái lập bước ghép và giải mã không mất mát. Ca tái lập bước ghép cần `tokenizer.model` của LLaMA-2; không có tệp này thì kết quả là 7 đạt, 1 bỏ qua.

Lệnh `evaluate` tính số token trên một từ, số ký tự trên một token, tỉ lệ âm tiết được mã hoá bằng một token, tỉ lệ token byte, số UNK, tỉ lệ giải mã đúng và độ nhạy với văn bản NFD.
