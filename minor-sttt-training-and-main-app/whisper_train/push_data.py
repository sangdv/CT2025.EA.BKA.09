import os
from huggingface_hub import HfApi, login

DATASET_DIR = "/home/nam/minhndn/dataset/dao_ls_ocr_30042026"
HF_REPO_ID = "elego/dao-ls-ocr-30042026"
HF_TOKEN = os.environ.get("HF_TOKEN")  # export HF_TOKEN ngoài terminal


def main():
    login(token=HF_TOKEN)
    api = HfApi()

    api.create_repo(repo_id=HF_REPO_ID, repo_type="dataset", private=True, exist_ok=True)

    print(f"--- Đang upload toàn bộ folder: {DATASET_DIR} ---")
    api.upload_folder(
        folder_path=DATASET_DIR,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message="Upload dataset",
    )

    print("\n🎉 ĐÃ ĐẨY TOÀN BỘ DỮ LIỆU LÊN HUB!")


if __name__ == "__main__":
    main()