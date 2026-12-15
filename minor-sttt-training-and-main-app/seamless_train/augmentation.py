import os
import random
import numpy as np
import torch
import librosa
import glob
import parselmouth
from parselmouth.praat import call
from speechbrain.augment.time_domain import (
    SpeedPerturb,
    DropChunk,
    DropFreq,
    AddReverb,
)

class AudioAugmentation:
    def __init__(
        self,
        sample_rate=16000,
        musan_path="/home/nam/minhndn/musan",
        prob_noise=0.3,
        prob_praat=0.2,
        prob_downsample=0.2,
        prob_spec_augment=0.5,
        prob_speed_perturb=0.3,
        prob_time_dropout=0.2,
        prob_freq_dropout=0.2,
        prob_clipping=0.1,
        prob_random_amp=0.3,
        prob_drop_bit=0.1,
        prob_reverb=0.2,
        prob_pitch_shift=0.3,
        noise_snr_db_range=(5, 15),
        speech_snr_db_range=(15, 25), # Tham số mới
        pitch_shift_semitones=(-3, 3),
        downsample_factors=(2, 4, 5),
        spec_freq_mask_param=27,
        spec_time_mask_param=100,
        spec_num_freq_masks=2,
        spec_num_time_masks=2,
        speed_perturb_factors=(90, 100, 110),
        time_drop_length_range=(0.01, 0.05),
        time_drop_count_range=(1, 5),
        freq_drop_width_range=(0.05, 0.15),
        freq_drop_count_range=(1, 3),
        clipping_factor_range=(0.3, 0.7),
        amp_factor_range=(0.5, 1.5),
        bit_depths=(8, 12, 14),
        reverb_rir_scale_range=(0.3, 0.8),
        reverb_csv_file_path=None,
    ):
        self.sample_rate = sample_rate
        
        self.prob_noise = prob_noise
        self.prob_praat = prob_praat
        self.prob_downsample = prob_downsample
        self.prob_spec_augment = prob_spec_augment
        self.prob_speed_perturb = prob_speed_perturb
        self.prob_time_dropout = prob_time_dropout
        self.prob_freq_dropout = prob_freq_dropout
        self.prob_clipping = prob_clipping
        self.prob_random_amp = prob_random_amp
        self.prob_drop_bit = prob_drop_bit
        self.prob_reverb = prob_reverb
        self.prob_pitch_shift = prob_pitch_shift

        self.noise_snr_db_range = noise_snr_db_range
        self.speech_snr_db_range = speech_snr_db_range # Gán tham số mới
        self.pitch_shift_semitones = pitch_shift_semitones
        self.downsample_factors = downsample_factors
        self.spec_freq_mask_param = spec_freq_mask_param
        self.spec_time_mask_param = spec_time_mask_param
        self.spec_num_freq_masks = spec_num_freq_masks
        self.spec_num_time_masks = spec_num_time_masks
        self.speed_perturb_factors = speed_perturb_factors
        self.time_drop_length_range = time_drop_length_range
        self.time_drop_count_range = time_drop_count_range
        self.freq_drop_width_range = freq_drop_width_range
        self.freq_drop_count_range = freq_drop_count_range
        self.clipping_factor_range = clipping_factor_range
        self.amp_factor_range = amp_factor_range
        self.bit_depths = bit_depths
        self.reverb_rir_scale_range = reverb_rir_scale_range

        # Tối ưu: Load danh sách file noise 1 lần duy nhất
        self.musan_path = musan_path
        self.noise_files = []
        if self.musan_path and os.path.exists(self.musan_path):
            self.noise_files = glob.glob(os.path.join(self.musan_path, "**", "*.wav"), recursive=True)
            if not self.noise_files:
                print(f"⚠️ Warning: Không tìm thấy file .wav nào trong {self.musan_path}")
        elif self.musan_path:
            print(f"⚠️ Warning: Đường dẫn MUSAN không tồn tại: {self.musan_path}")

        # Voice types cho Praat
        self.praat_voice_types = ["female_high", "female_low", "male_high", "male_low"]

        self._speed_perturb = SpeedPerturb(orig_freq=self.sample_rate, speeds=self.speed_perturb_factors)
        self._drop_chunk = DropChunk(
            drop_length_low=int(self.time_drop_length_range[0] * self.sample_rate),
            drop_length_high=int(self.time_drop_length_range[1] * self.sample_rate),
            drop_count_low=self.time_drop_count_range[0],
            drop_count_high=self.time_drop_count_range[1],
        )
        self._drop_freq = DropFreq(
            drop_freq_low=self.freq_drop_width_range[0],
            drop_freq_high=self.freq_drop_width_range[1],
            drop_freq_count_low=self.freq_drop_count_range[0],
            drop_freq_count_high=self.freq_drop_count_range[1],
        )
        self._add_reverb = AddReverb(reverb_csv_file_path, reverb_sample_rate=self.sample_rate, clean_sample_rate=self.sample_rate) if reverb_csv_file_path else None

    def add_noise(self, audio, sr):
        if not self.noise_files or random.random() > self.prob_noise:
            return audio
        try:
            # Lấy ngẫu nhiên 1 file noise
            noise_file = random.choice(self.noise_files)
            # Chỉ đọc một đoạn ngẫu nhiên dài bằng câu nói (file MUSAN dài tới ~17 phút;
            # load cả file trong 8 worker làm hết RAM -> worker bị OOM killer).
            import soundfile as sf
            info = sf.info(noise_file)
            need = int(np.ceil(len(audio) * info.samplerate / sr))
            start = random.randint(0, max(0, info.frames - need))
            noise_array, nsr = sf.read(noise_file, start=start, frames=need, dtype="float32", always_2d=True)
            noise_array = noise_array.mean(axis=1)
            if nsr != sr:
                noise_array = librosa.resample(noise_array, orig_sr=nsr, target_sr=sr)
            
            # --- KIỂM TRA ĐỂ PHÂN BIỆT LOẠI NHIỄU VÀ CHỌN SNR TƯƠNG ỨNG ---
            normalized_path = noise_file.replace("\\", "/")
            if "/speech/" in normalized_path or normalized_path.startswith("speech/"):
                active_snr_range = self.speech_snr_db_range
            else:
                active_snr_range = self.noise_snr_db_range
            # -------------------------------------------------------------
            
            speech_length = len(audio)
            noise_length = len(noise_array)
            
            if noise_length > speech_length:
                start_idx = random.randint(0, noise_length - speech_length)
                noise_array = noise_array[start_idx : start_idx + speech_length]
            else:
                repeats = int(np.ceil(speech_length / noise_length))
                noise_array = np.tile(noise_array, repeats)[:speech_length]
                
            snr_db = random.uniform(active_snr_range[0], active_snr_range[1])
            
            speech_power = np.sum(audio ** 2) / speech_length + 1e-8
            noise_power = np.sum(noise_array ** 2) / speech_length + 1e-8
            
            target_noise_power = speech_power / (10 ** (snr_db / 10))
            scale_factor = np.sqrt(target_noise_power / noise_power)
            
            noisy_speech = audio + (noise_array * scale_factor)
            return np.clip(noisy_speech, -1.0, 1.0).astype(np.float32)
        except Exception:
            return audio

    def apply_praat(self, audio, sr):
        if random.random() > self.prob_praat:
            return audio
        try:
            voice_type = random.choice(self.praat_voice_types)
            
            params = {
                "pitch_floor": 75,
                "pitch_ceiling": 600,
                "pitch_range_ratio": random.uniform(0.9, 1.1),
                "duration_factor": 1
            }
            
            if voice_type == "female_high":
                params["new_pitch_median"] = random.uniform(200, 260)
                params["formant_shift"] = random.uniform(1.1, 1.25)
            elif voice_type == "female_low":
                params["new_pitch_median"] = random.uniform(160, 190)
                params["formant_shift"] = random.uniform(1.0, 1.1)
            elif voice_type == "male_high":
                params["new_pitch_median"] = random.uniform(130, 160)
                params["formant_shift"] = random.uniform(0.9, 1.0)
            elif voice_type == "male_low":
                params["new_pitch_median"] = random.uniform(80, 120)
                params["formant_shift"] = random.uniform(0.8, 0.9)

            sound = parselmouth.Sound(audio, sampling_frequency=sr)
            
            manipulated_sound = call(sound, "Change gender", 
                                     params["pitch_floor"], params["pitch_ceiling"], 
                                     params["formant_shift"], params["new_pitch_median"], 
                                     params["pitch_range_ratio"], params["duration_factor"])
            
            output_array = manipulated_sound.values[0].astype(np.float32)
            return output_array
        except Exception:
            return audio

    def downsample_upsample(self, audio, sr):
        if random.random() > self.prob_downsample:
            return audio
        factor = random.choice(self.downsample_factors)
        target_sr = max(1000, int(sr // factor))
        if target_sr <= 0 or target_sr == sr:
            return audio
        y = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        y = librosa.resample(y, orig_sr=target_sr, target_sr=sr)
        return y.astype(np.float32)

    def spec_augment_features(self, feats):
        if random.random() > self.prob_spec_augment:
            return feats
        x = torch.from_numpy(feats) if isinstance(feats, np.ndarray) else feats
        if x.dim() == 2:
            x = x.unsqueeze(0)
        for _ in range(self.spec_num_freq_masks):
            p = min(self.spec_freq_mask_param, x.shape[1])
            if p > 0:
                f = random.randint(0, p)
                f0 = random.randint(0, x.shape[1] - f)
                x[:, f0:f0+f, :] = 0
        for _ in range(self.spec_num_time_masks):
            p = min(self.spec_time_mask_param, x.shape[2])
            if p > 0:
                t = random.randint(0, p)
                t0 = random.randint(0, x.shape[2] - t)
                x[:, :, t0:t0+t] = 0
        if x.shape[0] == 1:
            x = x.squeeze(0)
        return x.numpy() if isinstance(feats, np.ndarray) else x

    def speed_perturb(self, audio, sr):
        if random.random() > self.prob_speed_perturb:
            return audio
        try:
            x = torch.from_numpy(audio).unsqueeze(0).float()
            y = self._speed_perturb(x)
            return y.squeeze(0).numpy()
        except Exception:
            return audio

    def time_dropout(self, audio, sr):
        if random.random() > self.prob_time_dropout:
            return audio
        try:
            x = torch.from_numpy(audio).unsqueeze(0).float()
            lengths = torch.tensor([1.0])
            y = self._drop_chunk(x, lengths)
            return y.squeeze(0).numpy()
        except Exception:
            return audio

    def freq_dropout(self, audio, sr):
        if random.random() > self.prob_freq_dropout:
            return audio
        try:
            x = torch.from_numpy(audio).unsqueeze(0).float()
            y = self._drop_freq(x)
            return y.squeeze(0).numpy()
        except Exception:
            return audio

    def clipping(self, audio):
        if random.random() > self.prob_clipping:
            return audio
        factor = random.uniform(*self.clipping_factor_range)
        mv = np.abs(audio).max()
        th = mv * factor
        clipped = np.clip(audio, -th, th)
        if np.abs(clipped).max() > 0:
            clipped = clipped / np.abs(clipped).max() * mv
        return clipped.astype(np.float32)

    def random_amplitude(self, audio):
        if random.random() > self.prob_random_amp:
            return audio
        factor = random.uniform(*self.amp_factor_range)
        y = audio * factor
        mv = np.abs(y).max()
        return (y / mv).astype(np.float32) if mv > 1.0 else y.astype(np.float32)

    def drop_bit_resolution(self, audio):
        if random.random() > self.prob_drop_bit:
            return audio
        bd = random.choice(self.bit_depths)
        maxv = 2 ** (bd - 1)
        return (np.round(audio * maxv) / maxv).astype(np.float32)

    def add_reverb(self, audio, sr):
        if not self._add_reverb or random.random() > self.prob_reverb:
            return audio
        try:
            x = torch.from_numpy(audio).unsqueeze(0).float()
            y = self._add_reverb(x)
            return y.squeeze(0).numpy()
        except Exception:
            return audio

    def pitch_shift(self, audio, sr):
        if random.random() > self.prob_pitch_shift:
            return audio
        try:
            n_steps = random.uniform(*self.pitch_shift_semitones)
            y = librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
            return y.astype(np.float32)
        except Exception:
            return audio

    def augment_audio(self, audio, sr):
        audio = self.add_noise(audio, sr)       # Sử dụng MUSAN (đã phân biệt SNR)
        audio = self.apply_praat(audio, sr)     # Sử dụng Praat
        audio = self.downsample_upsample(audio, sr)
        audio = self.pitch_shift(audio, sr)
        audio = self.speed_perturb(audio, sr)
        audio = self.time_dropout(audio, sr)
        audio = self.freq_dropout(audio, sr)
        audio = self.clipping(audio)
        audio = self.random_amplitude(audio)
        audio = self.drop_bit_resolution(audio)
        audio = self.add_reverb(audio, sr)
        return audio

    def augment_features(self, input_features):
        return self.spec_augment_features(input_features)