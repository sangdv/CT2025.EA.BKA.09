from torch.utils.data import Dataset
import datasets as ds
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vieth_data import clean_text, load_split  # noqa: E402
import soundfile as sf
import librosa

class SeamlessDataset(Dataset):
    def __init__(self, hf_dataset, processor, augmentation=None, apply_augmentation=True, target_sr=16000):
        self.dataset = hf_dataset
        self.processor = processor
        self.augmentation = augmentation
        self.apply_augmentation = apply_augmentation
        self.target_sr = target_sr

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        audio_data = item["audio"]
        
        if isinstance(audio_data, dict) and 'array' in audio_data:
            audio_array = np.array(audio_data['array'], dtype=np.float32)
            sr = audio_data['sampling_rate']
        elif isinstance(audio_data, str):
            audio_array, sr = librosa.load(audio_data, sr=None, mono=True)
            audio_array = audio_array.astype(np.float32)
        else:
            try:
                audio_array = np.array(audio_data['array'], dtype=np.float32)
                sr = audio_data['sampling_rate']
            except (TypeError, KeyError):
                raise TypeError(f"Unsupported audio data type: {type(audio_data)}")

        if sr != self.target_sr:
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=self.target_sr)
            sr = self.target_sr

        if self.apply_augmentation and self.augmentation is not None:
            audio_array = self.augmentation.augment_audio(audio_array, sr)

        inputs = self.processor(audio=[audio_array], sampling_rate=sr, return_tensors="pt")
        input_features = inputs["input_features"][0]

        if self.apply_augmentation and self.augmentation is not None:
            input_features = self.augmentation.augment_features(input_features)

        # ViEthSpeech: nhãn tiếng Việt ở cột "text"; chuẩn hoá giống hệt bên whisper để so sánh công bằng
        text = clean_text(item["text"] if "text" in item else item["vi"])
        labels = self.processor.tokenizer(
            text_target=text, return_tensors="pt", padding=False, truncation=True, max_length=4096
        ).input_ids[0]

        return {"input_features": input_features, "labels": labels}


def load_datasets(cfg_data, processor):
    if cfg_data.dataset_name == "vieth":
        lim = getattr(cfg_data, "eval_limit_per_lang", 0)
        return load_split("train"), load_split("validation", limit_per_lang=lim)
    raw = ds.load_dataset(
        "parquet",
        data_files={
            "train": f"{cfg_data.dataset_name}/train/*.parquet",
            "validation": f"{cfg_data.dataset_name}/validation/*.parquet",
        },
    )
    # Lọc theo device
    # raw = raw.filter(lambda x: x.get("device", "").strip().lower() != cfg_data.filter_device_exclude.strip().lower(), num_proc=40)
    # Chuẩn hoá tần số mẫu
    raw = raw.cast_column("audio", ds.Audio(sampling_rate=cfg_data.sampling_rate))

    train_split = raw["train"]
    eval_split = raw["validation"]

    return train_split, eval_split