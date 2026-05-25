import subprocess
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MERGED_MODEL_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "merged"
    / "qwen2_5_7b_aethercv_merged"
)

GGUF_OUTPUT_DIR = (
    ROOT_DIR
    / "training"
    / "outputs"
    / "gguf"
)

GGUF_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FILE = (
    GGUF_OUTPUT_DIR
    / "aethercv-qwen2.5-7b.gguf"
)

# ============================================================
# LLAMA.CPP PATH
# ============================================================

LLAMACPP_DIR = Path(
    "llama.cpp"
)

CONVERT_SCRIPT = (
    LLAMACPP_DIR
    / "convert_hf_to_gguf.py"
)

# ============================================================
# EXPORT
# ============================================================

command = [
    "python",

    str(CONVERT_SCRIPT),

    str(MERGED_MODEL_DIR),

    "--outfile",
    str(OUTPUT_FILE),

    "--outtype",
    "q8_0",
]

print("=" * 60)
print("Exporting GGUF...")
print("=" * 60)

subprocess.run(
    command,
    check=True,
)

print("=" * 60)
print("GGUF export complete.")
print(f"Saved to: {OUTPUT_FILE}")
print("=" * 60)