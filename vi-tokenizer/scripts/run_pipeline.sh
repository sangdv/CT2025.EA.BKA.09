#!/usr/bin/env bash
# Quy trình đầy đủ tạo bộ tokenizer phát hành 260615_3.
# RAW trỏ tới thư mục dữ liệu thô đã tải về (xem README, mục Dữ liệu).
set -euo pipefail
RAW=${RAW:-raw}; WORK=${WORK:-data}; OUT=${OUT:-pretrained}
BASE=${BASE:-$OUT/llama2/tokenizer.model}   # tokenizer.model của Llama-2-7b-hf
mkdir -p "$WORK/clean" "$WORK/dedup" "$OUT"

# 1. Làm sạch theo nguồn (chuẩn hoá NFC được áp dụng trong mọi bộ làm sạch)
python -m vitok clean --name news   --kind news  --input "$RAW/news/*.parquet"          --output "$WORK/clean/news.jsonl"
python -m vitok clean --name books  --kind book  --input "$RAW/books/*.jsonl"           --output "$WORK/clean/books.jsonl"
python -m vitok clean --name laws   --kind law   --input "$RAW/laws/laws.parquet"       --output "$WORK/clean/laws.jsonl"
python -m vitok clean --name stocks --kind stock --input "$RAW/vietstock/*.json"        --output "$WORK/clean/stocks.jsonl"
python -m vitok clean --name viwiki --kind wiki  --input "$RAW/viwiki_extract/*/*.jsonl" --output "$WORK/clean/viwiki.jsonl"
python -m vitok clean --name culturax_vi --kind plain --input "$RAW/CulturaX-vi/*.parquet" \
       --sample-files 91 --output "$WORK/clean/culturax_vi.jsonl"

# 2. Khử trùng lặp: trong nguồn tin tức trước, sau đó toàn bộ các nguồn tiếng Việt
python -m vitok dedup --inputs "$WORK/clean/news.jsonl" --output "$WORK/dedup/news.jsonl"
python -m vitok dedup --threshold 0.8 --seed 73 --output "$WORK/dedup/all_vi.jsonl" --inputs \
       "$WORK/dedup/news.jsonl" "$WORK/clean/books.jsonl" "$WORK/clean/culturax_vi.jsonl" \
       "$WORK/clean/laws.jsonl" "$WORK/clean/stocks.jsonl" "$WORK/clean/viwiki.jsonl"

# 3. Xuất văn bản thuần làm đầu vào huấn luyện
python -m vitok export --inputs "$WORK/dedup/all_vi.jsonl" --output "$WORK/all_dedup_vi.txt"

# 4. Huấn luyện tokenizer tiếng Việt 20.000 token
python -m vitok train --config configs/vietnamese_sp_260615_3.json \
       --input "$WORK/all_dedup_vi.txt" --model-prefix "$OUT/vietnamese_sp_260615_3"

# 5. Ghép vào tokenizer LLaMA-2 (45.449 token), lưu dạng SentencePiece và Hugging Face
python -m vitok merge --base "$BASE" --vi "$OUT/vietnamese_sp_260615_3.model" --output "$OUT/vi_llama_260615_3"

# 6. Đánh giá
python -m vitok evaluate --baseline llama2 \
       --models vi="$OUT/vietnamese_sp_260615_3.model" vi_llama="$OUT/vi_llama_260615_3/sp/vietnamese_llama.model" llama2="$BASE" \
       --data vtb=eval/vtb.txt --json "$OUT/eval_260615_3.json"
