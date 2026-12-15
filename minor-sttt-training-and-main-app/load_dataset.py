from datasets import load_from_disk


unzip_target_path = "/home/annd/uynl/minor_asr/ViEthSpeech.zip"

loaded_dataset = load_from_disk(unzip_target_path)
print(loaded_dataset)

