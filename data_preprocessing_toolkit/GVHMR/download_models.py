import os
from huggingface_hub import hf_hub_download

# Optional: set HF_ENDPOINT in your shell if you want to use a Hugging Face mirror,
# e.g., export HF_ENDPOINT=https://hf-mirror.com

# Download tasks: (repo_id, filename, local_dir)
tasks = [
    ("camenduru/SMPLer-X", "SMPL_NEUTRAL.pkl", "inputs/checkpoints/body_models/smpl"),
    ("camenduru/SMPLer-X", "SMPLX_NEUTRAL.npz", "inputs/checkpoints/body_models/smplx"),
    ("camenduru/GVHMR", "dpvo/dpvo.pth", "inputs/checkpoints/dpvo"),
    ("camenduru/GVHMR", "gvhmr/gvhmr_siga24_release.ckpt", "inputs/checkpoints/gvhmr"),
    ("camenduru/GVHMR", "hmr2/epoch=10-step=25000.ckpt", "inputs/checkpoints/hmr2"),
    ("camenduru/GVHMR", "vitpose/vitpose-h-multi-coco.pth", "inputs/checkpoints/vitpose"),
    ("camenduru/GVHMR", "yolo/yolov8x.pt", "inputs/checkpoints/yolo"),
]

for repo, file, local_path in tasks:
    print(f"Downloading {file} to {local_path}...")
    hf_hub_download(
        repo_id=repo,
        filename=file,
        local_dir=local_path,
        local_dir_use_symlinks=False,
    )

print("All checkpoints downloaded successfully.")
