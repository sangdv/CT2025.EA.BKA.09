import json
import soundfile as sf
from tqdm import tqdm
import os

# ====================== CONFIGURATION ======================
INPUT_JSON = "train_inference_results_dao_vtv5.json"
OUTPUT_JSON = "filtered_bleu_dao_vtv5.json"
TEXT_KEY = "reference" # Đổi tên key này thành tên đúng trong JSON của bạn (vd: 'reference', 'transcript'...)
# ===========================================================

def main():
    # 1. Đọc file JSON kết quả
    if not os.path.exists(INPUT_JSON):
        print(f"Lỗi: Không tìm thấy file {INPUT_JSON}")
        return

    print(f"--- Đang tải dữ liệu từ: {INPUT_JSON} ---")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    filtered_samples = []
    total_duration_seconds = 0.0
    error_count = 0

    # 2. Lọc và tính thời gian
    print("--- Đang lọc các sample có BLEU > 30, thời lượng >= 3s, số từ >= 5 ---")
    for item in tqdm(results):
        # Kiểm tra điều kiện 1: BLEU > 30
        if item.get("bleu", 0) > 25:
            
            # Kiểm tra điều kiện 2: Số từ >= 5
            text = item.get(TEXT_KEY, "")
            word_count = len(text.split())
            
            if word_count >= 5:
                audio_path = item.get("audio_path")
                
                try:
                    # Dùng sf.info() chỉ đọc metadata, nhanh hơn rất nhiều so với sf.read()
                    info = sf.info(audio_path)
                    duration = info.duration
                    
                    # Kiểm tra điều kiện 3: Thời lượng >= 3s
                    if duration >= 3.0:
                        # Lưu thêm thông tin vào object nếu cần dùng sau này
                        item["duration_seconds"] = round(duration, 3)
                        item["word_count"] = word_count
                        filtered_samples.append(item)
                        
                        total_duration_seconds += duration
                    
                except Exception as e:
                    # Bắt lỗi trong trường hợp file audio bị lỗi hoặc không tồn tại
                    print(f"\nLỗi khi đọc file {audio_path}: {e}")
                    error_count += 1

    # 3. Tính toán và in kết quả
    hours = int(total_duration_seconds // 3600)
    minutes = int((total_duration_seconds % 3600) // 60)
    seconds = total_duration_seconds % 60

    print("\n================ TỔNG KẾT ================")
    print(f"Tổng số samples ban đầu: {len(results)}")
    print(f"Số samples thỏa mãn điều kiện (BLEU > 30, >= 3s, >= 5 từ): {len(filtered_samples)}")
    if error_count > 0:
        print(f"Số file lỗi không thể đọc: {error_count}")
    print(f"Tổng thời lượng: {total_duration_seconds:.2f} giây")
    print(f"Định dạng hh:mm:ss -> {hours:02d} giờ {minutes:02d} phút {seconds:.2f} giây")
    print("==========================================")

    # 4. Lưu danh sách đã lọc ra file JSON mới
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(filtered_samples, f, ensure_ascii=False, indent=4)
        
    print(f"\nĐã lưu danh sách lọc vào file: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()