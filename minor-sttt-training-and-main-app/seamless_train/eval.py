import torch
import gc
import evaluate
from tqdm import tqdm
from torch.utils.data import DataLoader

from config import DataConfig, ModelConfig, TrainConfig
from dataset import SeamlessDataset, load_datasets
from model_wrapper import build_processor_and_model
from collator import DataCollatorSpeechSeq2SeqWithPadding

# Fix for PyTorch 2.6+ checkpoint loading
_original_torch_load = torch.load
def _patched_torch_load(f, *args, **kwargs):
    if 'weights_only' not in kwargs and isinstance(f, str) and 'checkpoint' in f:
        kwargs['weights_only'] = False
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_torch_load


def run_eval(checkpoint_path: str = None):
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    model_path = checkpoint_path if checkpoint_path else train_cfg.output_dir
    print(f"Loading model from: {model_path}")

    processor, model, device = build_processor_and_model(
        model_name=model_path,
        tgt_lang=model_cfg.tgt_lang,
        max_new_tokens=model_cfg.max_new_tokens,
    )
    model.eval()

    # Load only the validation split
    _, eval_split = load_datasets(data_cfg, processor)
    eval_dataset = SeamlessDataset(eval_split, processor, augmentation=None, apply_augmentation=False)
    print(f"Validation samples: {len(eval_dataset)}")

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    dataloader = DataLoader(
        eval_dataset,
        batch_size=train_cfg.per_device_eval_batch_size,
        collate_fn=data_collator,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    all_predictions = []
    all_references = []

    print("Running inference on validation set...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_features = batch["input_features"].to(device)
            labels = batch["labels"]

            generated_ids = model.generate(
                input_features=input_features,
                max_new_tokens=model_cfg.max_new_tokens,
            )

            pred_str = processor.batch_decode(generated_ids, skip_special_tokens=True)

            label_ids = labels.numpy().copy()
            label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
            ref_str = processor.batch_decode(label_ids, skip_special_tokens=True)

            all_predictions.extend(pred_str)
            all_references.extend(ref_str)

    # Print a few examples
    print("\n--- Sample predictions ---")
    for i in range(min(5, len(all_predictions))):
        print(f"[{i}] REF : {all_references[i]}")
        print(f"[{i}] PRED: {all_predictions[i]}")
        print()

    # Compute BLEU directly with sacrebleu
    # sacrebleu expects references as a list of lists: [[ref1], [ref2], ...]
    bleu_metric = evaluate.load("sacrebleu")
    result = bleu_metric.compute(
        predictions=all_predictions,
        references=[[ref] for ref in all_references],
    )

    print("=== Evaluation Results ===")
    print(f"  BLEU: {result['score']:.4f}")

    # Clean up
    del model, eval_dataset, dataloader
    gc.collect()
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    CHECKPOINT_PATH = None  # e.g. "/path/to/checkpoint-119196"
    run_eval(checkpoint_path="/home/nam/minhndn/seamless_train/dao_s2t_seamless_14042026/checkpoint-111332")