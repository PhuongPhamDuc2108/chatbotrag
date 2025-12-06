# file: download_model.py
from huggingface_hub import snapshot_download

model_id = "5CD-AI/Vintern-Embedding-1B"
# Tải toàn bộ file của model và lưu vào thư mục có tên "vintern-local"
snapshot_download(repo_id=model_id, local_dir="vintern-local", local_dir_use_symlinks=False)

print(f"Đã tải xong model {model_id} vào thư mục 'vintern-local'")