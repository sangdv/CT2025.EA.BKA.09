import os
import torch
import gc
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

# Fix for PyTorch 2.6+ checkpoint loading with numpy
# Allow all numpy types during checkpoint loading
import numpy as np
import torch.serialization

# Monkey patch torch.load to use weights_only=False for checkpoint loading
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    # For checkpoint files, use weights_only=False
    if 'weights_only' not in kwargs and isinstance(f, str) and 'checkpoint' in f:
        kwargs['weights_only'] = False
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load

from config import DataConfig, AugmentConfig, ModelConfig, TrainConfig
from augmentation import AudioAugmentation
from dataset import SeamlessDataset, load_datasets
from model_wrapper import build_processor_and_model
from collator import DataCollatorSpeechSeq2SeqWithPadding
from metrics import build_metrics

def main():
    data_cfg = DataConfig()
    aug_cfg = AugmentConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    # Build processor & model
    processor, model, device = build_processor_and_model(
        model_name=model_cfg.model_name,
        tgt_lang=model_cfg.tgt_lang,
        max_new_tokens=model_cfg.max_new_tokens,
    )

    # Augmentation (tuỳ chọn)
    augmentation = None
    if aug_cfg.enable:
        augmentation = AudioAugmentation(
            sample_rate=data_cfg.sampling_rate,
            
            # --- CÁC THAM SỐ MỚI ĐÃ ĐƯỢC THÊM VÀO ĐÂY ---
            musan_path=aug_cfg.musan_path,                # Thay vì noise_dataset
            prob_praat=aug_cfg.prob_praat,                # Thêm xác suất Praat
            speech_snr_db_range=aug_cfg.speech_snr_db_range, # Mức ồn cho thư mục speech
            prob_pitch_shift=aug_cfg.prob_pitch_shift,    # Xác suất pitch shift
            pitch_shift_semitones=aug_cfg.pitch_shift_semitones, # Range của pitch shift
            # ---------------------------------------------
            
            prob_noise=aug_cfg.prob_noise,
            prob_downsample=aug_cfg.prob_downsample,
            prob_spec_augment=aug_cfg.prob_spec_augment,
            prob_speed_perturb=aug_cfg.prob_speed_perturb,
            prob_time_dropout=aug_cfg.prob_time_dropout,
            prob_freq_dropout=aug_cfg.prob_freq_dropout,
            prob_clipping=aug_cfg.prob_clipping,
            prob_random_amp=aug_cfg.prob_random_amp,
            prob_drop_bit=aug_cfg.prob_drop_bit,
            prob_reverb=aug_cfg.prob_reverb,
            noise_snr_db_range=aug_cfg.noise_snr_db_range,
            downsample_factors=aug_cfg.downsample_factors,
            spec_freq_mask_param=aug_cfg.spec_freq_mask_param,
            spec_time_mask_param=aug_cfg.spec_time_mask_param,
            spec_num_freq_masks=aug_cfg.spec_num_freq_masks,
            spec_num_time_masks=aug_cfg.spec_num_time_masks,
            speed_perturb_factors=aug_cfg.speed_perturb_factors,
            time_drop_length_range=aug_cfg.time_drop_length_range,
            time_drop_count_range=aug_cfg.time_drop_count_range,
            freq_drop_width_range=aug_cfg.freq_drop_width_range,
            freq_drop_count_range=aug_cfg.freq_drop_count_range,
            clipping_factor_range=aug_cfg.clipping_factor_range,
            amp_factor_range=aug_cfg.amp_factor_range,
            bit_depths=aug_cfg.bit_depths,
            reverb_rir_scale_range=aug_cfg.reverb_rir_scale_range,
            reverb_csv_file_path=aug_cfg.reverb_csv_file_path,
        )

    if os.environ.get("SMOKE"):  # chạy thử nhanh: SMOKE=1 bash train.sh
        data_cfg.eval_limit_per_lang = 8
        train_cfg.num_train_epochs = 1
        train_cfg.output_dir = os.environ.get("SMOKE_OUT", "/tmp/seamless_smoke")
    train_split, eval_split = load_datasets(data_cfg, processor)
    if os.environ.get("SMOKE"):
        train_split = train_split.shuffle(seed=0).select(range(128))
    train_dataset = SeamlessDataset(train_split, processor, augmentation, apply_augmentation=aug_cfg.enable)
    
    eval_dataset = SeamlessDataset(eval_split, processor, augmentation, apply_augmentation=False)

    # Training args (sử dụng tham số an toàn—đã sửa 'evaluation_strategy')
    training_args = Seq2SeqTrainingArguments(
        output_dir=train_cfg.output_dir,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=train_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        num_train_epochs=train_cfg.num_train_epochs,
        save_strategy=train_cfg.save_strategy,
        logging_strategy="steps",
        logging_steps=train_cfg.logging_steps,
        learning_rate=train_cfg.learning_rate,
        warmup_ratio=train_cfg.warmup_ratio,
        fp16=train_cfg.fp16 and torch.cuda.is_available(),
        bf16=train_cfg.bf16 and torch.cuda.is_available(),
        predict_with_generate=train_cfg.predict_with_generate,
        load_best_model_at_end=train_cfg.eval_strategy != "no",
        metric_for_best_model="bleu",
        greater_is_better=True,
        push_to_hub=train_cfg.push_to_hub,
        hub_model_id=train_cfg.hub_model_id,
        hub_token=train_cfg.hub_token,
        # huggingface sẽ coi repo là private nếu model đầu tiên tạo private
        report_to=list(train_cfg.report_to),
        remove_unused_columns=train_cfg.remove_unused_columns,
        save_total_limit=train_cfg.save_total_limit,
        generation_max_length=train_cfg.generation_max_length,
        dataloader_num_workers=train_cfg.dataloader_num_workers,
        dataloader_persistent_workers=train_cfg.dataloader_persistent_workers,
        eval_strategy=train_cfg.eval_strategy,  # "no"/"steps"/"epoch"
        ddp_find_unused_parameters=train_cfg.ddp_find_unused_parameters,
    )

    # Collator & metrics
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    compute_metrics = build_metrics(processor)

    # Trainer — dùng tokenizer/feature_extractor chuẩn thay vì processing_class
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # (Tuỳ chọn) Đánh giá trước train
    # if training_args.evaluation_strategy != "no":
    #     print("Evaluating before training...")
    #     _ = trainer.predict(eval_dataset)

    print("Starting training...")
    # Muốn train tiếp: đặt RESUME=<đường dẫn checkpoint>
    trainer.train(resume_from_checkpoint=os.environ.get("RESUME") or None)

    # Save cuối
    if trainer.is_world_process_zero():
        print("Saving final model & processor...")
        trainer.save_model()
        processor.save_pretrained(training_args.output_dir)
    
    # Clean up memory
    del model, trainer, train_dataset
    if eval_dataset is not None:
        del eval_dataset
    gc.collect()
    torch.cuda.empty_cache()

    # (Tuỳ chọn) Đánh giá sau train
    # if training_args.evaluation_strategy != "no":
    #     print("Evaluating after training...")
    #     _ = trainer.predict(eval_dataset)

if __name__ == "__main__":
    main()
