# viet_asr: huấn luyện nhận dạng tiếng nói tiếng Việt

Mã nguồn fine-tune và đánh giá mô hình nhận dạng tiếng nói (ASR) tiếng Việt trên bộ dữ liệu
[OpenViSpeech](https://huggingface.co/datasets/NamCyan/OpenViSpeech) (185,6 giờ, 16 kHz).
Hai họ mô hình được hỗ trợ với cùng một quy trình chia dữ liệu và chấm điểm:

| Mô hình | Framework | Tham số | WER test zero-shot | WER test fine-tune |
|---|---|---:|---:|---:|
| **Zipformer-vi** (transducer) | k2 / icefall / lhotse | 68,6M | 9,74 | **5,86** |
| PhoWhisper-medium | Hugging Face Transformers | 763,9M | 12,35 | 7,24 |
| PhoWhisper-small | Hugging Face Transformers | 241,7M | 14,58 | 8,40 |

Tập test: 2.000 câu (6,5 giờ), gồm 14 tập podcast không xuất hiện khi train.

Mã nguồn: <https://github.com/sangdv/CT2025.EA.BKA.09/tree/main/viet-asr>

Mô hình đã tinh chỉnh: [Releases](https://github.com/sangdv/CT2025.EA.BKA.09/releases), thẻ dự kiến `viet-asr-zipformer` và `viet-asr-phowhisper` (**chưa tải lên**). Giải nén Zipformer vào `models/zipformer-vi/` (gồm `model.pt`, `bpe.model`, `tokens.txt`) để dùng ngay mã trong `infer/`.

## 1. Cài đặt

```bash
conda create -n viet_asr python=3.11 -y && conda activate viet_asr
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install k2==1.24.4.dev20260625+cuda12.8.torch2.8.0 -f https://k2-fsa.github.io/k2/cuda.html
pip install -r requirements.txt

# icefall: cung cấp mô hình Zipformer, optimizer, beam search
git clone https://github.com/k2-fsa/icefall.git icefall
```

`zipformer_recipe/` chỉ chứa 3 file đã sửa cho OpenViSpeech. Các module còn lại được nạp từ
`icefall/egs/librispeech/ASR/zipformer` qua `PYTHONPATH`. Các script `.sh` tự đặt biến này.

Các script `.sh` dùng `python` trong env đang kích hoạt. Có thể chỉ định khác bằng `PY=/đường/dẫn/python`.

## 2. Dữ liệu và checkpoint gốc

```bash
python pull_data.py                       # tải OpenViSpeech -> data/OpenViSpeech/
python prepare_data.py --num-workers 24   # ~1 giờ
```

`prepare_data.py` thực hiện:

1. Chuẩn hoá nhãn (NFC, chữ thường, bỏ dấu câu); loại các câu chứa `<unk>`.
2. Chia **train / dev / test theo tập podcast** (seed 42): mỗi tập podcast nằm trọn trong một split;
   nguồn gộp (Common Voice, sách nói...) lấy mẫu theo câu; câu train trùng nhãn với dev/test bị loại.
   Kết quả: `splits/{train,dev,test}.jsonl`.
3. Trích fbank 80 chiều (lhotse, lưu lilcom) -> `data/fbank/openvi_cuts_{split}.jsonl.gz`.
4. Tạo bản manifest chữ **hoa** cho Zipformer -> `data/fbank/zipformer/` (BPE gốc dùng chữ hoa).

Checkpoint Zipformer gốc: tải từ Hugging Face `zzasdf/viet_iter3_pseudo_label` (Apache-2.0) và đặt như sau:

```
pretrained/zipformer_vi/exp/pretrained.pt
pretrained/zipformer_vi/lang/bpe.model
pretrained/zipformer_vi/lang/tokens.txt
```

PhoWhisper (`vinai/PhoWhisper-*`) được tải tự động từ Hugging Face.

## 3. Zipformer

```bash
bash run_zipformer.sh zeroshot     # decode checkpoint gốc trên test
bash run_zipformer.sh finetune     # fine-tune (biến môi trường: EPOCHS=10 GPU=0 MAXDUR=600)
bash run_zipformer_decode.sh       # avg checkpoint epoch 3–4 và 8–10, greedy + beam 4, dev + test
```

Checkpoint lưu tại `zipformer_recipe/exp_ft/`. Dev loss thấp nhất ở epoch 3, nên cấu hình tốt nhất là
`--epoch 4 --avg 2 --use-averaged-model True` với `modified_beam_search`, beam 4.

## 4. PhoWhisper

```bash
# Zero-shot
python whisper_eval.py --model vinai/PhoWhisper-medium --name phowhisper-medium_zeroshot

# Fine-tune (đánh giá mỗi 1000 step, giữ checkpoint có WER dev thấp nhất)
python whisper_finetune.py --model vinai/PhoWhisper-medium --out exp/phowhisper-medium-ft \
    --epochs 2 --bs 8 --grad-accum 4 --lr 5e-6 --grad-ckpt
python whisper_eval.py --model exp/phowhisper-medium-ft --name phowhisper-medium_ft

# PhoWhisper-small: --epochs 3 --bs 16 --grad-accum 2 --lr 1e-5
```

## 5. Chấm điểm

```bash
python rescore.py      # chấm lại mọi results/*.hyp.tsv, tách podcast/gộp -> results/summary.md
```

Mọi mô hình được chấm bằng cùng quy trình trong `asr_common.py`: NFC, chữ thường, bỏ dấu câu,
đổi số sang chữ (`2020` -> *hai nghìn không trăm hai mươi*), thống nhất vị trí dấu thanh
(*hoà* -> *hòa*), rồi tính WER/CER bằng `jiwer`.

## 6. Suy luận và demo

Mã suy luận (nhận dạng file, streaming, demo Gradio) nằm riêng trong thư mục [`infer/`](infer/README.md).
Dùng mô hình đã fine-tune ở các bước trên:

```bash
python infer/export_zipformer.py --exp-dir zipformer_recipe/exp_ft --epoch 4 --avg 2 \
    --lang-dir pretrained/zipformer_vi/lang --out-dir models/zipformer-vi
python infer/app.py --zipformer models/zipformer-vi
```

## 7. Kiến trúc mã nguồn

```text
pull_data.py ─> prepare_data.py ─┬> zipformer_recipe/ ─> zipformer_to_results.py ─┐
                                 └> whisper_finetune.py ─> whisper_eval.py ───────┴> rescore.py
                                          asr_common.py: chuẩn hoá và chấm điểm dùng chung
mô hình tốt nhất ─> infer/export_zipformer.py ─> infer/inference.py ─> transcribe.py, app.py
```

Hai họ mô hình dùng chung cách chia tập và cách chấm điểm nên kết quả so sánh được trực tiếp.

Kiểm tra mã suy luận với checkpoint thật bằng `infer/test_inference.py` (cần GPU, dữ liệu và mô hình); kết quả WER, CER, RTF cho chế độ offline và streaming nằm trong `infer/README.md`, mục 7. Các hàm xử lý văn bản, chấm điểm và phân đoạn theo luồng có 17 ca kiểm thử đơn vị, chạy trên CPU, không cần dữ liệu và mô hình:

```bash
pip install pytest
python -m pytest -q tests
```


| File | Nội dung |
|---|---|
| `pull_data.py` | Tải OpenViSpeech từ Hugging Face |
| `prepare_data.py` | Chuẩn hoá nhãn, chia split, trích fbank, manifest Zipformer |
| `asr_common.py` | Đọc split, giải mã audio, số -> chữ, chuẩn hoá dấu thanh, WER/CER |
| `whisper_eval.py` | Đánh giá PhoWhisper, đo RTF |
| `whisper_finetune.py` | Fine-tune PhoWhisper |
| `zipformer_recipe/asr_datamodule.py` | Data module icefall + `openvi_cuts(split)` |
| `zipformer_recipe/finetune.py` | Fine-tune Zipformer trên OpenViSpeech |
| `zipformer_recipe/decode.py` | Decode Zipformer, tham số `--test-sets` |
| `run_zipformer.sh`, `run_zipformer_decode.sh` | Chạy zero-shot / fine-tune / decode Zipformer |
| `zipformer_to_results.py` | Chuyển `recogs-*.txt` của icefall sang `results/*.hyp.tsv` |
| `rescore.py` | Chấm lại và sinh `results/summary.md` |
| `infer/` | Suy luận, streaming, demo Gradio (xem `infer/README.md`) |
| `tests/` | Kiểm thử đơn vị |

Thư mục sinh ra khi chạy (đã có trong `.gitignore`): `data/`, `splits/`, `pretrained/`, `exp/`,
`zipformer_recipe/exp_*/`, `models/`, `results/`, `icefall/`.

## 8. Phần cứng tham khảo

1 × NVIDIA RTX PRO 6000 Blackwell (dùng ~28 GB). Fine-tune Zipformer 10 epoch: ~45 phút;
PhoWhisper-small 3 epoch: ~45 phút; PhoWhisper-medium 2 epoch: ~143 phút.

## 9. Giấy phép

Mã nguồn phát hành theo **MIT License** (xem `LICENSE`). Ba file trong `zipformer_recipe/`
sửa từ icefall giữ giấy phép Apache-2.0. Trọng số pretrained và dữ liệu tuân theo giấy phép riêng:
Zipformer gốc Apache-2.0, PhoWhisper BSD-3-Clause, OpenViSpeech theo dataset card.
