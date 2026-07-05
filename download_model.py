from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/embeddinggemma-300m",
    local_dir="./models/embeddinggemma-300m",
    local_dir_use_symlinks=False,
)
print("✅ Model downloaded to ./models/embeddinggemma-300m")