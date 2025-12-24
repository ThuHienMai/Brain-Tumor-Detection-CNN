from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _list_class_dirs(raw_dir: Path) -> list[Path]:
    return [
        path
        for path in raw_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    ]


def _reset_processed_dirs(processed_dir: Path, clean: bool) -> None:
    split_dirs = [processed_dir / split for split in ("train", "val", "test")]
    for split_dir in split_dirs:
        if split_dir.exists():
            if not clean:
                raise SystemExit(
                    f"{split_dir} already exists. Use --clean to overwrite."
                )
            shutil.rmtree(split_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)


def _transfer_file(source: Path, target_dir: Path, move_files: bool) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / source.name
    if move_files:
        shutil.move(source, destination)
    else:
        shutil.copy2(source, destination)


def split_dataset(
    raw_dir: Path,
    processed_dir: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    move_files: bool,
    clean: bool,
) -> None:
    if not raw_dir.exists():
        raise SystemExit(f"Raw data directory not found: {raw_dir}")

    ratio_total = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_total, 1.0):
        raise SystemExit("Train/val/test ratios must sum to 1.0.")

    _reset_processed_dirs(processed_dir, clean=clean)
    rng = np.random.default_rng(seed)

    for class_dir in _list_class_dirs(raw_dir):
        images = [
            path
            for path in class_dir.iterdir()
            if path.is_file() and not path.name.startswith(".")
        ]

        if not images:
            print(f"Skipping empty class directory: {class_dir.name}")
            continue

        rng.shuffle(images)
        total = len(images)
        train_count = int(total * train_ratio)
        val_count = int(total * val_ratio)
        test_count = total - train_count - val_count

        splits = {
            "train": images[:train_count],
            "val": images[train_count : train_count + val_count],
            "test": images[train_count + val_count :],
        }

        print(
            f"{class_dir.name}: train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )

        for split_name, split_images in splits.items():
            target_dir = processed_dir / split_name / class_dir.name
            for image_path in split_images:
                _transfer_file(image_path, target_dir, move_files)

    print(f"Processed data written to {processed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split raw images into train/val/test folders."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing train/val/test folders before splitting.",
    )

    args = parser.parse_args()

    split_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        move_files=args.move,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
