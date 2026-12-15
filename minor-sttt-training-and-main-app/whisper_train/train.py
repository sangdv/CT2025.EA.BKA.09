import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
from datasets import load_from_disk, DatasetDict
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import jiwer
import argparse
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vieth_data import clean_text, load_split  # noqa: E402


# ====================== Collator: tính features on-the-fly ======================
@dataclass
class DataCollatorWhisperOnTheFly:
    processor: Any
    sampling_rate: int = 16000
    max_target_len: int = 448  # an toàn để tránh label quá dài
    decoder_start_token_id: int = None  # <|startoftranscript|>

    def _load_audio_from_item(self, item: Dict) -> np.ndarray:
        """
        item['audio'] ở decode=False thường có dạng {'path': str} (hoặc chuỗi path).
        Nếu đã có 'array' thì dùng luôn.
        """
        a = item["audio"]
        if isinstance(a, dict) and "array" in a and "sampling_rate" in a:
            arr = a["array"]
            sr_orig = a["sampling_rate"]
        else:
            import soundfile as sf

            path = a.get("path") if isinstance(a, dict) else a
            arr, sr_orig = sf.read(path, always_2d=False)

        # Mono
        if hasattr(arr, "ndim") and arr.ndim > 1:
            arr = arr.mean(axis=1)

        # Resample nếu cần về self.sampling_rate
        if sr_orig != self.sampling_rate:
            try:
                import torchaudio.functional as AF

                arr = AF.resample(
                    torch.from_numpy(arr).float(), sr_orig, self.sampling_rate
                ).numpy()
            except Exception:
                try:
                    import librosa

                    arr = librosa.resample(
                        y=arr.astype(np.float32),
                        orig_sr=sr_orig,
                        target_sr=self.sampling_rate,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Need resample from {sr_orig} to {self.sampling_rate} but no resampler available"
                    ) from e

        # Trim zeros đuôi + pad 50ms
        pad_len = int(0.05 * self.sampling_rate)
        arr = np.trim_zeros(arr, "b")
        if pad_len > 0:
            arr = np.concatenate([arr, np.zeros(pad_len, dtype=arr.dtype)])
        return arr

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        # 1) audio -> log-Mel (mở file theo batch)
        arrays = [self._load_audio_from_item(f) for f in features]
        feats = self.processor.feature_extractor(
            arrays,
            sampling_rate=self.sampling_rate,
            return_attention_mask=False,
            return_tensors="pt",
        )
        batch = {"input_features": feats.input_features}

        # 2) labels (truncate an toàn để tránh vượt giới hạn decoder)
        texts = [clean_text(f["text"]) for f in features]
        enc = self.processor.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_target_len,
        )
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": ids} for ids in enc.input_ids], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # bỏ <|startoftranscript|> ở đầu nhãn: model tự thêm decoder_start_token khi shift-right.
        # (Bản gốc so với bos_token_id = <|endoftext|> nên không bao giờ cắt -> nhãn bị lặp SOT.)
        start_id = self.decoder_start_token_id or self.processor.tokenizer.bos_token_id
        if labels.size(1) > 0 and (labels[:, 0] == start_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ================================== CLI =======================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True, type=str)
    ap.add_argument("--model_name", default="openai/whisper-small", type=str)
    ap.add_argument("--output_dir", default="./outputs", type=str)
    ap.add_argument("--language", default="vietnamese", type=str)
    ap.add_argument("--task", default="transcribe", type=str)

    # map nhẹ để tính input_length (dùng group_by_length cho tiết kiệm padding)
    ap.add_argument("--num_proc", default=1, type=int)

    # train params
    ap.add_argument("--per_device_train_batch_size", default=8, type=int)
    ap.add_argument("--per_device_eval_batch_size", default=8, type=int)
    ap.add_argument("--gradient_accumulation_steps", default=4, type=int)
    ap.add_argument("--learning_rate", default=1e-5, type=float)
    ap.add_argument("--warmup_steps", default=50, type=int)
    ap.add_argument("--num_train_epochs", default=100, type=float)
    ap.add_argument("--logging_steps", default=25, type=int)
    ap.add_argument("--max_train_samples", default=0, type=int, help="chạy thử: chỉ dùng N câu train")
    ap.add_argument("--eval_limit_per_lang", default=0, type=int,
                    help="ViEthSpeech: giới hạn số câu dev mỗi ngôn ngữ khi eval trong lúc train (0 = tất cả)")

    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gradient_checkpointing", action="store_true")

    # DataLoader tiết kiệm RAM
    ap.add_argument("--dataloader_num_workers", default=16, type=int)
    ap.add_argument("--dataloader_pin_memory", action="store_true")
    ap.add_argument("--group_by_length", action="store_true")

    # W&B
    ap.add_argument("--wandb_project", default=None, type=str)
    ap.add_argument("--wandb_run", default=None, type=str)
    ap.add_argument("--wandb_api_key", default=None, type=str)

    # Top-k keep
    ap.add_argument("--top_k", default=3, type=int)
    ap.add_argument("--keep_latest", action="store_true")

    return ap.parse_args()


def main():
    args = parse_args()

    # W&B
    if args.wandb_api_key:
        os.environ["WANDB_API_KEY"] = args.wandb_api_key
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_run:
        os.environ["WANDB_RUN_NAME"] = args.wandb_run

    # ================== Dataset (load_from_disk do make_dataset.py đã save) ==================
    from datasets import Audio, DatasetDict as HFDatasetDict
    if args.dataset_dir == "vieth":
        # ViEthSpeech: split theo bản ghi, tạo bởi ../prepare_vieth.py
        ds = HFDatasetDict({
            "train": load_split("train").shuffle(seed=42).select(range(args.max_train_samples))
            if args.max_train_samples else load_split("train"),
            "validation": load_split("validation", limit_per_lang=args.eval_limit_per_lang),
        })
    else:
        ds = load_from_disk(args.dataset_dir)

    # Đảm bảo có đúng 2 cột: audio, text (audio là đường dẫn hoặc dict {'path': ...})
    for split in list(ds.keys()):
        keep = {"audio_path", "text", "audio"}
        drop = [c for c in ds[split].column_names if c not in keep]
        if drop:
            ds[split] = ds[split].remove_columns(drop)

    # Nếu trước đó lưu tên cột 'audio_path', đổi về 'audio'
    if (
        "train" in ds
        and "audio" not in ds["train"].column_names
        and "audio_path" in ds["train"].column_names
    ):
        ds = ds.rename_column("audio_path", "audio")
        for split in list(ds.keys()):
            if (
                "audio" not in ds[split].column_names
                and "audio_path" in ds[split].column_names
            ):
                ds[split] = ds[split].rename_column("audio_path", "audio")

    # Chỉ cast trên train; sau đó xử lý validation rỗng kế thừa schema
    train = ds["train"]
    validation = ds.get("validation") if "validation" in ds else train.select(range(0))
    
    ds = HFDatasetDict({"train": train, "validation": validation})

    # ================== Processor & Model ==================
    processor = WhisperProcessor.from_pretrained(
        args.model_name, language=args.language, task=args.task
    )

    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    # Nhãn có <|vi|><|transcribe|> -> lúc generate cũng phải ép đúng ngôn ngữ/task
    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = None
    model.config.use_cache = False  # quan trọng khi bật gradient checkpointing
    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    # ================== Metrics ==================
    def compute_metrics(pred):
        import sacrebleu

        pred_ids = pred.predictions
        pred_ids[pred_ids == -100] = processor.tokenizer.pad_token_id
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = [clean_text(t) for t in processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)]
        label_str = [clean_text(t) for t in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        return {
            "bleu": sacrebleu.corpus_bleu(pred_str, [label_str]).score,
            "chrf": sacrebleu.corpus_chrf(pred_str, [label_str]).score,
            "wer": 100 * jiwer.wer(label_str, [p or "<empty>" for p in pred_str]),
        }

    # ================== Collator ==================
    data_collator = DataCollatorWhisperOnTheFly(
        processor=processor, sampling_rate=16000,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ================== Training args ==================
    has_eval = len(ds["validation"]) > 0

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        # Tham số đúng tên
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch",
        save_total_limit=max(1, int(args.top_k)),  # giữ tối đa top_k checkpoint
        predict_with_generate=bool(has_eval),
        generation_max_length=225,
        report_to=["tensorboard"] + (["wandb"] if args.wandb_project else []),
        load_best_model_at_end=bool(has_eval),
        metric_for_best_model="bleu" if has_eval else None,
        greater_is_better=True if has_eval else None,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=args.dataloader_pin_memory,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        group_by_length=args.group_by_length,
    )

    # ================== Trainer ==================
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"] if has_eval else None,
        data_collator=data_collator,
        compute_metrics=compute_metrics if has_eval else None,
        processing_class=processor.feature_extractor,
    )

    # ================== Train ==================
    trainer.train()

    # lưu model tốt nhất (theo BLEU dev) + processor
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
