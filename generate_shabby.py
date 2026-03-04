import os
import sys
import argparse
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Import the exact Augraphy components you requested
from augraphy import (
    AugraphyPipeline,
    InkBleed, BleedThrough, InkShifter,
    PaperFactory, ColorPaper, WaterMark,
    DirtyDrum, LightingGradient, SubtleNoise, Jpeg,
    Brightness, LowInkPeriodicLines, LowInkRandomLines,
    Folding, PageBorder, ShadowCast, Faxify, Moire,
)

# ── Global pipeline (one per worker process) ─────────────────────────────────

_pipeline = None

def _init_worker():
    """Initialize the pipeline once per CPU core."""
    global _pipeline
    
    _pipeline = AugraphyPipeline(
        ink_phase=[
            InkBleed(p=0.4),
            InkShifter(p=0.3),
        ],
        paper_phase=[
            PaperFactory(p=0.5),
            ColorPaper(p=0.3),
            WaterMark(p=0.3),
        ],
        post_phase=[
            DirtyDrum(p=0.3, noise_intensity=0.1),
            LightingGradient(p=0.4, max_brightness=220, min_brightness=100),
            SubtleNoise(p=0.5),
            Jpeg(p=0.5),
            Brightness(p=0.4, brightness_range=(0.75, 1.25)),
            LowInkPeriodicLines(p=0.2, count_range=(1, 4)),
            LowInkRandomLines(p=0.2, count_range=(1, 4)),
            Folding(p=0.3),
            PageBorder(p=0.4),
            Faxify(p=0.2, monochrome=False),
            Moire(p=0.3),
        ],
    )

# ── Per-image worker function ─────────────────────────────────────────────────

def _process_one(args: tuple) -> tuple[str, bool, str]:
    """
    Process a single GT image using OpenCV, save as JPG, delete source on error.
    """
    src_path, dst_path, skip_existing = args

    if skip_existing and os.path.exists(dst_path):
        return src_path, True, "skipped"

    try:
        # Use Pillow to read — far more robust than cv2.imread (handles
        # non-ASCII paths, CMYK JPEGs, EXIF orientation, truncated files, etc.)
        with Image.open(src_path) as pil_img:
            pil_img.load()          # force full decode so truncation is caught here
            pil_img = pil_img.convert("RGB")

        # Convert RGB → BGR numpy array (augraphy / cv2 convention)
        cv2_img = np.array(pil_img, dtype=np.uint8)[:, :, ::-1]

        # Run the augmentations
        result = _pipeline(cv2_img)
        noisy = result["output"] if isinstance(result, dict) else result

        # Save EXCLUSIVELY as a JPG with 90 quality to save space
        cv2.imwrite(dst_path, noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        return src_path, True, ""

    except Exception as exc:
        # ERROR DETECTED: Delete the original corrupt GT file
        try:
            if os.path.exists(src_path):
                os.remove(src_path)
                status_msg = f"DELETED corrupt source: {exc}"
            else:
                status_msg = f"File already missing: {exc}"
        except OSError as os_err:
            status_msg = f"FAILED to delete corrupt source: {os_err}"
            
        return src_path, False, status_msg

# ── Directory discovery ───────────────────────────────────────────────────────

VALID_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def _collect_tasks(root: Path, skip_existing: bool) -> list[tuple]:
    tasks = []
    splits = [d for d in root.iterdir() if d.is_dir()]

    for split_dir in sorted(splits):
        # We need to find the subdirectory inside split_dir (like train_cleaned inside train)
        subdirs = [d for d in split_dir.iterdir() if d.is_dir()]
        if not subdirs:
            continue
            
        gt_dir = subdirs[0] # Using the first subdirectory (e.g. train_cleaned, test_cleaned)
        shabby_dir = split_dir / f"{split_dir.name}_shabby"

        if not gt_dir.exists():
            continue

        shabby_dir.mkdir(exist_ok=True)

        for img_file in gt_dir.iterdir():
            if img_file.suffix.lower() not in VALID_EXTS:
                continue
            
            # FORCE the destination file to be a .jpg, regardless of the source extension
            dst = shabby_dir / f"{img_file.stem}.jpg"
            
            tasks.append((str(img_file), str(dst), skip_existing))

    return tasks

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/ramachandra/Desktop/temp_project/images")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        sys.exit(f"[ERROR] Root directory not found: {root}")

    tasks = _collect_tasks(root, args.skip_existing)
    if not tasks:
        sys.exit("[INFO] No images to process.")

    errors = []
    
    # Spawn context is required to avoid memory leaks with OpenCV
    ctx = mp.get_context("spawn")

    print(f"\nStarting high-speed processing of {len(tasks)} images with {args.workers} workers...")
    print("Output format: Compressed JPG (Quality: 90)\n")

    with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
        with tqdm(total=len(tasks), unit="img", dynamic_ncols=True) as pbar:
            
            # Chunksize=32 keeps the CPU fed without bottlenecking the main process
            iterator = pool.imap_unordered(_process_one, tasks, chunksize=32)
            
            for src, ok, msg in iterator:
                if not ok:
                    errors.append((os.path.basename(src), msg))
                pbar.update(1)

    print(f"\n{'='*60}")
    print(f"Done. Successfully Processed: {len(tasks) - len(errors)}")
    print(f"Corrupt Files Deleted: {len(errors)}")
    
    if errors:
        print(f"\nSummary of deleted files (first 20):")
        for name, msg in errors[:20]:
            print(f"  - {name}: {msg}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
