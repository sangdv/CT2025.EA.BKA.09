
from datasets import load_dataset

DATASET_ID = "NamCyan/OpenViSpeech"
OUTPUT_DIR = "./data/OpenViSpeech"

def main():
    print(f"Downloading dataset: {DATASET_ID}")

    dataset = load_dataset(DATASET_ID)

    print("\nDataset structure:")
    print(dataset)

    dataset.save_to_disk(OUTPUT_DIR)

    print(f"\nDataset successfully saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
