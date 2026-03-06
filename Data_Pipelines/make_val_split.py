"""
make_val_split.py

Moves a random fraction of paired (cleaned, shabby) images out of the train
directories and into sibling val directories. Only images that exist in BOTH
train_cleaned and train_shabby are eligible, guaranteeing the moved pairs are
always complete. The move is atomic on the same filesystem (os.rename), so no
data is duplicated on disk.

Default split: 10 % of available pairs. Override via ``val_fraction`` in main.
"""

import logging
import random
from pathlib import Path


def _setup_logging() -> logging.Logger:
    """Attach an INFO-level stderr handler to the named logger."""
    logger = logging.getLogger("val_split")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def main(
    train_cleaned: str,
    train_shabby: str,
    val_cleaned: str,
    val_shabby: str,
    val_fraction: float = 0.10,
    seed: int = 42,
) -> None:
    """
    Collect all filenames present in both *train_cleaned* and *train_shabby*,
    sample *val_fraction* of them, then move each selected file from its train
    directory to the corresponding val directory. Both halves of every pair are
    always moved together so the split directories remain consistent.
    """
    tc = Path(train_cleaned)
    ts = Path(train_shabby)
    vc = Path(val_cleaned)
    vs = Path(val_shabby)

    vc.mkdir(parents=True, exist_ok=True)
    vs.mkdir(parents=True, exist_ok=True)

    logger = _setup_logging()

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    cleaned_names = {p.name for p in tc.iterdir() if p.suffix.lower() in valid_exts}
    shabby_names  = {p.name for p in ts.iterdir() if p.suffix.lower() in valid_exts}
    paired = sorted(cleaned_names & shabby_names)

    if not paired:
        logger.error("No paired images found between %s and %s.", tc, ts)
        return

    n_val = max(1, round(len(paired) * val_fraction))
    random.seed(seed)
    selected = random.sample(paired, n_val)

    logger.info(
        "Total pairs: %d | val fraction: %.0f%% | moving: %d pairs",
        len(paired), val_fraction * 100, n_val,
    )

    moved, failed = 0, 0
    for name in selected:
        try:
            (tc / name).rename(vc / name)
            (ts / name).rename(vs / name)
            moved += 1
            logger.debug("Moved pair: %s", name)
        except Exception as exc:
            failed += 1
            logger.error("Failed to move %s: %s", name, exc)

    logger.info("Done — %d pair(s) moved, %d failed.", moved, failed)


if __name__ == "__main__":
    base = "/home/ramachandra/Desktop/temp_project/images"
    main(
        train_cleaned=f"{base}/train/train_cleaned",
        train_shabby=f"{base}/train/train_shabby",
        val_cleaned=f"{base}/val/val_cleaned",
        val_shabby=f"{base}/val/val_shabby",
        val_fraction=0.10,
        seed=42,
    )
