import urllib.request
from pathlib import Path

DATA_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/"
    "resolve/main/TinyStoriesV2-GPT4-valid.txt"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "tinystories_2mb.txt"
TARGET_BYTES = 2 * 1024 * 1024  # 2 MB
DELIMITER = "<|endoftext|>"


def download_subset(
    url: str = DATA_URL,
    output_path: Path = OUTPUT_PATH,
    target_bytes: int = TARGET_BYTES,
) -> None:
    """Stream a ~2 MB subset of TinyStories without downloading the full file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(url) as response:
        raw_bytes = response.read(target_bytes)

    text = raw_bytes.decode("utf-8", errors="ignore")
    last_sep = text.rfind(DELIMITER)
    if last_sep != -1:
        text = text[: last_sep + len(DELIMITER)]

    output_path.write_text(text, encoding="utf-8")
    print(f"Saved {len(text):,} chars to {output_path}")


if __name__ == "__main__":
    download_subset()