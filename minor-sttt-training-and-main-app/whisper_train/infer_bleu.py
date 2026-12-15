import os
import json
import numpy as np
import torch
import sacrebleu
import soundfile as sf
from tqdm import tqdm
from datasets import load_from_disk
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# ====================== CONFIGURATION ======================
CONFIG = {
    "checkpoint_path": "/home/nam/minhndn/whisper_train/whisper_train/outputs_phowhisper_small_dao_vtv5/checkpoint-25080",
    "dataset_dir": "/home/nam/minhndn/align/vtv5_dao_whisper_hf_dataset",
    "output_json": "train_inference_results_dao_vtv5.json",
    "language": "vietnamese",
    "task": "transcribe",
    "batch_size": 16,
    "sampling_rate": 16000,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}
# ===========================================================


def main():
    # 1. Load Model & Processor
    print(f"--- Loading model from: {CONFIG['checkpoint_path']} ---")
    processor = WhisperProcessor.from_pretrained(CONFIG['checkpoint_path'])
    model = WhisperForConditionalGeneration.from_pretrained(CONFIG['checkpoint_path']).to(CONFIG['device'])
    model.eval()

    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=CONFIG['language'],
        task=CONFIG['task']
    )

    # 2. Load Dataset
    print(f"--- Loading dataset from: {CONFIG['dataset_dir']} ---")
    ds = load_from_disk(CONFIG['dataset_dir'])
    train_ds = ds["train"]

    print(f"Columns: {train_ds.column_names}")

    # Get the raw Arrow table — this completely bypasses datasets' audio decoding
    arrow_table = train_ds.data

    # Extract all audio paths and texts from Arrow directly
    audio_col = arrow_table.column("audio")
    text_col = arrow_table.column("text")

    total = len(audio_col)
    results = []

    # 3. Inference Loop
    print(f"--- Starting inference on {total} samples ---")

    for i in tqdm(range(0, total, CONFIG['batch_size'])):
        end = min(i + CONFIG['batch_size'], total)

        input_audios = []
        audio_paths = []
        references = []

        for idx in range(i, end):
            # Extract from Arrow — returns a Python dict like {'path': '...', 'bytes': None}
            audio_entry = audio_col[idx].as_py()
            if isinstance(audio_entry, dict):
                path = audio_entry.get("path", "unknown")
            else:
                path = str(audio_entry)

            audio_paths.append(path)
            references.append(str(text_col[idx].as_py()))

            # Load audio with soundfile
            arr, sr = sf.read(path, always_2d=False)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != CONFIG['sampling_rate']:
                import librosa
                arr = librosa.resample(
                    y=arr.astype(np.float32),
                    orig_sr=sr,
                    target_sr=CONFIG['sampling_rate']
                )
            input_audios.append(arr.astype(np.float32))

        # Process audio to Mel-spectrogram
        inputs = processor(
            input_audios,
            sampling_rate=CONFIG['sampling_rate'],
            return_tensors="pt"
        ).to(CONFIG['device'])

        # Generate
        with torch.no_grad():
            generated_ids = model.generate(inputs.input_features)

        predictions = processor.batch_decode(generated_ids, skip_special_tokens=True)

        # Calculate BLEU
        for path, pred, ref in zip(audio_paths, predictions, references):
            bleu_score = sacrebleu.sentence_bleu(pred, [ref]).score
            results.append({
                "audio_path": path,
                "predicted": pred,
                "reference": ref,
                "bleu": round(bleu_score, 2)
            })

    # 5. Save Results
    with open(CONFIG['output_json'], "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n--- Process Complete ---")
    print(f"Results saved to: {CONFIG['output_json']}")

    if results:
        avg_bleu = sum(r['bleu'] for r in results) / len(results)
        print(f"Average BLEU Score: {avg_bleu:.2f}")


if __name__ == "__main__":
    main()