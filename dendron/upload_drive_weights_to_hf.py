"""
Zero-GPU Streaming Helper: Push Large Dendron Checkpoints from Google Drive to Hugging Face Hub.

Usage (e.g., in a free CPU-only Google Colab session with Google Drive mounted — 0.00 GPU CU spent):
    !pip install -q huggingface_hub safetensors
    from google.colab import drive
    drive.mount('/content/drive')
    import os
    os.environ["HF_TOKEN"] = "<YOUR_HF_WRITE_TOKEN>"
    !python upload_drive_weights_to_hf.py
"""

import os
from pathlib import Path
from huggingface_hub import HfApi


DRIVE_ROOT = Path(os.environ.get("DENDRON_DRIVE_ROOT", "/content/drive/MyDrive/DendroLiquid_Lab"))
APACHE_REPO_ID = os.environ.get("DENDRON_HF_REPO", "Huan111111/Dendron")

# Apache-2.0 eligible artifacts ONLY (tabula-rasa 400M + Qwen3.5-4B Apache-2.0 delta weights).
# NOTE: Dendron-3B (built on Qwen2.5-3B-Instruct) inherits the Qwen Research License and is
# intentionally excluded from the Apache-2.0 repository; upload it separately if desired under
# a dedicated repo tagged `license: other` (`qwen-research`).
APACHE_ARTIFACTS = [
    # (relative path under DRIVE_ROOT, destination path in Huan111111/Dendron)
    ("run_400M_dendro_liquid_hyb/tokenizer_bilingual_32k.json", "Dendron-400M/tokenizer_bilingual_32k.json"),
    ("run_400M_dendro_liquid_hyb/eval_400M_full_report.json", "Dendron-400M/eval_400M_full_report.json"),
    ("run_400M_dendro_liquid_hyb/ckpt_400M_sft_chat_final.pt", "Dendron-400M/ckpt_400M_sft_chat_final.pt"),
    ("run_400M_dendro_liquid_hyb/ckpt_400M_base_5B_final.pt", "Dendron-400M/ckpt_400M_base_5B_final.pt"),
    ("run_4B_qwen35_dendron/dendron_35_4b_eval_report.json", "Dendron-3.5-4B/dendron_35_4b_eval_report.json"),
    ("run_4B_qwen35_dendron/dendron_35_4b_stage2_best.pt", "Dendron-3.5-4B/dendron_35_4b_stage2_best.pt"),
    ("run_4B_qwen35_dendron/dendron_35_4b_final_delta.pt", "Dendron-3.5-4B/dendron_35_4b_final_delta.pt"),
]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Please set HF_TOKEN environment variable with a Hugging Face write token.")

    api = HfApi(token=token)
    uploaded = 0
    for rel_src, dst_in_repo in APACHE_ARTIFACTS:
        src_path = DRIVE_ROOT / rel_src
        if not src_path.exists():
            print(f"[SKIP - not found at {src_path}]")
            continue
        size_mib = src_path.stat().st_size / (1024 ** 2)
        print(f"[UPLOADING] {src_path.name} ({size_mib:.2f} MiB) -> {APACHE_REPO_ID}:{dst_in_repo}")
        api.upload_file(
            path_or_fileobj=str(src_path),
            path_in_repo=dst_in_repo,
            repo_id=APACHE_REPO_ID,
            repo_type="model",
        )
        uploaded += 1

    print(f"Done. Uploaded {uploaded} file(s) to https://huggingface.co/{APACHE_REPO_ID}")


if __name__ == "__main__":
    main()
