"""Fine-tune PhoWhisper trên OpenViSpeech (train split), chọn checkpoint theo WER dev.

Ví dụ (1 GPU):
  CUDA_VISIBLE_DEVICES=0 python whisper_finetune.py --model vinai/PhoWhisper-small \
      --out exp/phowhisper-small-ft --epochs 3 --bs 16 --grad-accum 2 --lr 1e-5
"""
import argparse
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                          WhisperProcessor)

from asr_common import decode_audio, load_split, normalize_hyp, open_hf_dataset, wer_cer


class WhisperDS(Dataset):
    def __init__(self, rows, proc, train: bool):
        self.rows, self.proc, self.train = rows, proc, train
        self.ds = None  # mở lazily trong từng worker

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.ds is None:
            self.ds = open_hf_dataset()
        r = self.rows[i]
        wav = decode_audio(self.ds[r["idx"]]["audio"]["bytes"])
        if self.train:  # augmentation nhẹ: thay đổi âm lượng
            wav = wav * random.uniform(0.6, 1.4)
        feats = self.proc.feature_extractor(wav, sampling_rate=16000).input_features[0]
        labels = self.proc.tokenizer(r["text"]).input_ids[:448]
        return {"input_features": feats, "labels": labels}


@dataclass
class Collator:
    proc: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, feats):
        x = self.proc.feature_extractor.pad([{"input_features": f["input_features"]} for f in feats],
                                            return_tensors="pt")
        y = self.proc.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
        labels = y["input_ids"].masked_fill(y.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        x["labels"] = labels
        return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vinai/PhoWhisper-small")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--max-dur", type=float, default=30.0)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--report-to", default="tensorboard", help="tensorboard,wandb")
    p.add_argument("--run-name", default=None)
    a = p.parse_args()

    proc = WhisperProcessor.from_pretrained(a.model, language="vi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.model)
    model.generation_config.language = "vi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if a.grad_ckpt:
        model.config.use_cache = False

    train_rows = [r for r in load_split("train", a.max_train) if r["duration"] <= a.max_dur]
    dev_rows = load_split("dev")
    train_ds = WhisperDS(train_rows, proc, train=True)
    dev_ds = WhisperDS(dev_rows, proc, train=False)

    def compute_metrics(pred):
        ids = pred.predictions
        ids = np.where(ids != -100, ids, proc.tokenizer.pad_token_id)
        lab = np.where(pred.label_ids != -100, pred.label_ids, proc.tokenizer.pad_token_id)
        hyps = [normalize_hyp(h) for h in proc.batch_decode(ids, skip_special_tokens=True)]
        refs = proc.batch_decode(lab, skip_special_tokens=True)
        w, c = wer_cer(refs, hyps)
        return {"wer": w, "cer": c}

    args = Seq2SeqTrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs * 2,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        warmup_steps=a.warmup,
        num_train_epochs=a.epochs,
        lr_scheduler_type="linear",
        bf16=True,
        gradient_checkpointing=a.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if a.grad_ckpt else None,
        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=50,
        report_to=a.report_to.split(","),
        run_name=a.run_name,
        dataloader_num_workers=a.num_workers,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=42,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=Collator(proc, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics, processing_class=proc.feature_extractor,
    )
    trainer.train()
    trainer.save_model(a.out)
    proc.save_pretrained(a.out)
    print(trainer.evaluate())


if __name__ == "__main__":
    main()
