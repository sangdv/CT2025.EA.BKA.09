"""Gộp checkpoint Zipformer đã fine-tune thành 1 thư mục mô hình dùng cho suy luận.

Trung bình tham số giống decode.py (--use-averaged-model True): mô hình = trung bình chạy
(model_avg) trên các bước thuộc epoch (epoch-avg, epoch]. Kết quả:

  <out-dir>/model.pt     {"model": state_dict, "params": cấu hình mô hình}
  <out-dir>/bpe.model    mô hình BPE (SentencePiece)
  <out-dir>/tokens.txt   bảng token (nếu có)

Ví dụ (cấu hình tốt nhất: trung bình epoch 3–4):
  python infer/export_zipformer.py --exp-dir zipformer_recipe/exp_ft --epoch 4 --avg 2 \
      --lang-dir pretrained/zipformer_vi/lang --out-dir models/zipformer-vi
"""
import argparse
import shutil
from pathlib import Path

import torch

from inference import ZipformerASR, setup_icefall

# Khoá cấu hình không cần cho suy luận (đường dẫn, trạng thái huấn luyện, ...)
_SKIP = {"exp_dir", "bpe_model", "manifest_dir", "finetune_ckpt", "env_info", "tensorboard",
         "master_port", "world_size", "best_train_loss", "best_valid_loss", "train_loss"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", type=Path, required=True)
    p.add_argument("--epoch", type=int, default=4)
    p.add_argument("--avg", type=int, default=2)
    p.add_argument("--use-averaged-model", type=int, default=1)
    p.add_argument("--lang-dir", type=Path, required=True, help="thư mục chứa bpe.model, tokens.txt")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()

    setup_icefall()
    from icefall.checkpoint import average_checkpoints, average_checkpoints_with_averaged_model

    end = a.exp_dir / f"epoch-{a.epoch}.pt"
    if a.use_averaged_model:
        start = a.exp_dir / f"epoch-{a.epoch - a.avg}.pt"
        print(f"Trung bình (model_avg) từ {start.name} (không gồm) đến {end.name}")
        state = average_checkpoints_with_averaged_model(str(start), str(end))
    else:
        files = [str(a.exp_dir / f"epoch-{e}.pt") for e in range(a.epoch - a.avg + 1, a.epoch + 1)]
        print("Trung bình:", files)
        state = average_checkpoints(files)

    ckpt = torch.load(end, map_location="cpu", weights_only=False)
    params = {k: v for k, v in ckpt.items()
              if k not in _SKIP and isinstance(v, (int, float, str, bool)) and not isinstance(v, torch.Tensor)}
    params["export"] = {"epoch": a.epoch, "avg": a.avg, "use_averaged_model": bool(a.use_averaged_model)}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "params": params}, a.out_dir / "model.pt")
    for f in ("bpe.model", "tokens.txt"):
        if (a.lang_dir / f).exists():
            shutil.copy(a.lang_dir / f, a.out_dir / f)

    asr = ZipformerASR(a.out_dir, device="cpu")  # kiểm tra nạp lại được (strict)
    print(f"Đã lưu {a.out_dir}/model.pt ({asr.num_params / 1e6:.1f}M tham số, causal={asr.params.causal})")


if __name__ == "__main__":
    main()
