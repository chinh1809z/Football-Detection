from pathlib import Path
import random
import json


# =========================
# Configuration
# =========================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "datasets" / "raw" / "train"
OUTPUT_FILE = ROOT / "configs" / "sequence_split.json"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.2

RANDOM_SEED = 42


# =========================
# Get valid sequences
# =========================

def get_sequences():
    sequences = []

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {RAW_DIR}"
        )

    for seq_dir in sorted(RAW_DIR.iterdir()):

        if not seq_dir.is_dir():
            continue

        required_paths = [
            seq_dir / "img1",
            seq_dir / "gt" / "gt.txt",
            seq_dir / "gameinfo.ini",
            seq_dir / "seqinfo.ini"
        ]

        if all(path.exists() for path in required_paths):
            sequences.append(seq_dir.name)
        else:
            print(f"Skipping incomplete sequence: {seq_dir.name}")

    return sequences


# =========================
# Split sequences
# =========================

def split_sequences(sequences):

    random.seed(RANDOM_SEED)

    sequences = sequences.copy()
    random.shuffle(sequences)

    train_size = int(len(sequences) * TRAIN_RATIO)

    train_sequences = sequences[:train_size]
    val_sequences = sequences[train_size:]

    return {
        "train": sorted(train_sequences),
        "val": sorted(val_sequences)
    }


# =========================
# Save split
# =========================

def save_split(splits):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            splits,
            f,
            indent=4,
            ensure_ascii=False
        )


# =========================
# Main
# =========================

def main():

    sequences = get_sequences()

    if len(sequences) < 2:
        raise ValueError(
            "At least 2 valid sequences are required."
        )

    splits = split_sequences(sequences)

    save_split(splits)

    print("\nDataset splitting completed!")
    print("-" * 35)

    print(f"Total sequences: {len(sequences)}")
    print(
        f"Train: {len(splits['train'])} "
        f"({len(splits['train']) / len(sequences) * 100:.1f}%)"
    )
    print(
        f"Validation: {len(splits['val'])} "
        f"({len(splits['val']) / len(sequences) * 100:.1f}%)"
    )

    print("-" * 35)
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
