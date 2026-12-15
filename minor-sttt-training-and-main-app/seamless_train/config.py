from dataclasses import dataclass
import os

@dataclass
class DataConfig:
    dataset_name: str = "vieth"  # ViEthSpeech, split tạo bởi ../prepare_vieth.py
    sampling_rate: int = 16000
    # Lọc dữ liệu: loại bỏ thiết bị "True Coffee"
    filter_device_exclude: str = "True Coffee"
    use_test_as_eval: bool = False  # dùng train làm eval nếu False

@dataclass
@dataclass
class AugmentConfig:
    enable: bool = True
    
    # Paths and Probs for Musan and Praat
    musan_path: str = "/storage/dao_stt/musan"  # ĐƯỜNG DẪN TỚI THƯ MỤC GỐC MUSAN
    prob_noise: float = 0.3
    prob_praat: float = 0.2
    
    # Tham số gốc
    prob_downsample: float = 0.2
    prob_spec_augment: float = 0.5
    prob_speed_perturb: float = 0.3
    prob_time_dropout: float = 0.2
    prob_freq_dropout: float = 0.2
    prob_clipping: float = 0.1      
    prob_random_amp: float = 0.3
    prob_drop_bit: float = 0.1
    prob_reverb: float = 0.2
    prob_pitch_shift: float = 0.3
    
    # Cấu hình SNR tách biệt
    noise_snr_db_range: tuple = (5, 15)       # Mức SNR cho noise/music (ồn to)
    speech_snr_db_range: tuple = (15, 25)     # Mức SNR cho speech (tiếng người nhỏ hơn về background)
    
    pitch_shift_semitones: tuple = (-3, 3)
    downsample_factors: tuple = (2, 4, 5)
    spec_freq_mask_param: int = 27
    spec_time_mask_param: int = 100
    spec_num_freq_masks: int = 2
    spec_num_time_masks: int = 2
    speed_perturb_factors: tuple = (90, 100, 110)
    time_drop_length_range: tuple = (0.01, 0.05)
    time_drop_count_range: tuple = (1, 5)
    freq_drop_width_range: tuple = (0.05, 0.15)
    freq_drop_count_range: tuple = (1, 3)
    clipping_factor_range: tuple = (0.3, 0.7)
    amp_factor_range: tuple = (0.5, 1.5)
    bit_depths: tuple = (8, 12, 14)
    reverb_rir_scale_range: tuple = (0.3, 0.8)
    reverb_csv_file_path: str | None = None

@dataclass
class ModelConfig:
    model_name: str = "facebook/hf-seamless-m4t-medium"
    tgt_lang: str = "vie"
    max_new_tokens: int = 4096

@dataclass
class TrainConfig:
    output_dir: str = "./outputs_seamless_medium_vieth"
    push_to_hub: bool = False
    hub_model_id: str = "nhatminh/muong_s2t_seamless_16112025"
    hub_private_repo: bool = False
    hub_token: str | None = os.environ.get("HF_TOKEN")

    num_train_epochs: int = 50  # train tiếp từ epoch 10 (checkpoint-56930) tới 50
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    gradient_checkpointing: bool = False
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.1
    fp16: bool = False
    bf16: bool = True  # Blackwell: bf16 ổn định hơn fp16
    logging_steps: int = 50
    save_total_limit: int = 3  # load_best_model_at_end luôn giữ thêm checkpoint tốt nhất
    eval_strategy: str = "epoch"  # "no" | "steps" | "epoch"
    save_strategy: str = "epoch"
    report_to: tuple = ("tensorboard",) + (("wandb",) if os.environ.get("WANDB_API_KEY") else ())
    remove_unused_columns: bool = False
    predict_with_generate: bool = True
    generation_max_length: int = 448
    dataloader_num_workers: int = 4  # 8 worker + augmentation làm hết RAM máy dùng chung
    dataloader_persistent_workers: bool = True
    ddp_find_unused_parameters: bool = True
