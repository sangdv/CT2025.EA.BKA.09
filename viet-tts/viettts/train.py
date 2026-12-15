"""Build and execute the ZipVoice fine-tuning command."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import DATA_PREFIX, ROOT, resolve_checkpoint, run, upstream_env


def build_command(args):
    model_dir = args.model_dir.resolve()
    model_cfg, token_file, checkpoint = resolve_checkpoint(model_dir, args.checkpoint)
    work_dir = args.work_dir.resolve()
    prepared = work_dir / ("manifests" if args.on_the_fly_feats else "fbank")
    for split in ("train", "dev"):
        f = prepared / f"{DATA_PREFIX}_cuts_{split}.jsonl.gz"
        if not f.is_file():
            raise FileNotFoundError(f"Thiếu {f}. Chạy python -m viettts.prepare trước.")
    if args.num_iters <= 0 or args.batch_duration <= 0 or args.num_workers < 0 or args.learning_rate <= 0:
        raise ValueError("Các tham số num_iters / batch_duration / learning_rate phải dương; num_workers >= 0")
    if int(args.batch_duration) != args.batch_duration:
        raise ValueError("ZipVoice --max-duration chỉ nhận số giây nguyên; hãy dùng --batch-duration 30 thay vì 30.5")
    exp_dir = args.exp_dir.resolve()
    return [
        sys.executable, "-m", "zipvoice.bin.train_zipvoice",
        "--world-size", str(args.world_size),
        "--start-epoch", str(args.start_epoch),
        "--tensorboard", "true" if args.tensorboard else "false",
        "--use-fp16", "true" if args.fp16 else "false",
        "--finetune", "true", "--base-lr", str(args.learning_rate),
        "--num-iters", str(args.num_iters),
        "--save-every-n", str(args.save_every),
        "--average-period", str(args.average_period),
        "--max-duration", str(int(args.batch_duration)),
        "--min-len", "1.0", "--max-len", "20.0",
        "--model-config", str(model_cfg), "--checkpoint", str(checkpoint),
        "--tokenizer", "espeak", "--lang", "vi", "--token-file", str(token_file),
        "--dataset", "custom",
        "--train-manifest", str(prepared / f"{DATA_PREFIX}_cuts_train.jsonl.gz"),
        "--dev-manifest", str(prepared / f"{DATA_PREFIX}_cuts_dev.jsonl.gz"),
        "--exp-dir", str(exp_dir),
        "--num-workers", str(args.num_workers),
        "--num-buckets", str(args.num_buckets),
        "--drop-last", "false",
        "--on-the-fly-feats", "true" if args.on_the_fly_feats else "false",
        "--seed", str(args.seed),
    ]


def get_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "zipvoice_vi_base")
    p.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn tuyệt đối/ tương đối đến checkpoint .pt (nếu nhiều file)")
    p.add_argument("--work-dir", type=Path, default=ROOT / "data" / "prepared")
    p.add_argument("--exp-dir", type=Path, default=ROOT / "runs" / "viettts_finetune")
    p.add_argument("--num-iters", type=int, default=1000)
    p.add_argument("--start-epoch", type=int, default=1, help="Resume from exp-dir/epoch-(start_epoch-1).pt")
    p.add_argument("--batch-duration", type=int, default=120, help="Tổng thời lượng audio mỗi batch (giây nguyên); giảm khi OOM")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--average-period", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-buckets", type=int, default=10)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--on-the-fly-feats", action="store_true", help="Nếu chỉ chạy prepare --until tokens")
    p.add_argument("--dry-run", action="store_true", help="In lệnh và kiểm tra file nhưng không chạy GPU")
    return p


def main(argv=None):
    p = get_parser()
    args = p.parse_args(argv)
    if args.world_size < 1 or args.save_every < 1 or args.average_period < 1 or args.num_buckets < 1 or args.start_epoch < 1:
        p.error("world-size, save-every, average-period, num-buckets phải >=1")
    env = upstream_env(require_source=not args.dry_run)
    cmd = build_command(args)
    print(f"Model: {args.model_dir}\nIterations: {args.num_iters}; batch duration: {args.batch_duration}s\n", flush=True)
    if not args.dry_run:
        if args.start_epoch <= 1 and args.exp_dir.is_dir() and list(args.exp_dir.glob("checkpoint-*.pt")):
            p.error(f"{args.exp_dir} đã có checkpoint. Chọn --exp-dir mới để tránh trộn các lần huấn luyện.")
        args.exp_dir.mkdir(parents=True, exist_ok=True)
        (args.exp_dir / "launcher_args.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    run(cmd, env=env, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
