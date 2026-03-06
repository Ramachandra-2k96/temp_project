"""
create_synthetic_degradation.py

CPU-parallel synthetic degradation pipeline. Reads clean JPEG/PNG images from
train_cleaned, applies an Augraphy ink/paper/post degradation pipeline, and
writes the results to the sibling train_shabby directory at JPEG quality 85.

Resume behaviour: any output file that already exists on disk is silently
skipped, so the script can be interrupted and safely re-run. All activity is
written both to a log file inside the output directory and (warnings+) to stderr.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, redirect_stderr
from pathlib import Path

import cv2
import numpy as np
from augraphy import (
    AugraphyPipeline,
    BleedThrough,
    ColorPaper,
    DirtyDrum,
    Folding,
    InkBleed,
    InkShifter,
    Letterpress,
    LightingGradient,
    LowInkPeriodicLines,
    LowInkRandomLines,
    Moire,
    PageBorder,
    Scribbles,
    ShadowCast,
    SubtleNoise,
    WaterMark,
)
from PIL import Image
from tqdm import tqdm

_VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

_worker_pipeline: AugraphyPipeline | None = None


def _setup_logging(log_path: Path) -> logging.Logger:
    """Attach a DEBUG-level file handler and a WARNING-level stderr handler to the named logger."""
    logger = logging.getLogger("degradation")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(logging.WARNING)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _make_pipeline() -> AugraphyPipeline:
    """Instantiate the fixed Augraphy degradation pipeline used for every image."""
    return AugraphyPipeline(
        ink_phase=[
            InkBleed(),
            BleedThrough(),
            InkShifter(p=0.3),
            Letterpress(
                n_samples=(200, 400),
                n_clusters=(20, 50),
                std_range=(1500, 4000),
                value_range=(230, 255),
                value_threshold_range=(150, 180),
                blur=1,
                p=0.4,
            ),
        ],
        paper_phase=[
            ColorPaper(p=0.3),
            WaterMark(p=0.3),
        ],
        post_phase=[
            LightingGradient(p=0.5),
            SubtleNoise(p=0.5),
            LowInkPeriodicLines(p=0.3),
            LowInkRandomLines(p=0.3),
            Folding(p=0.3),
            PageBorder(p=0.4),
            ShadowCast(p=0.4, shadow_opacity_range=(0.1, 0.2)),
            Scribbles(p=0.2),
            Moire(p=0.3),
        ],
    )


def _worker_init() -> None:
    """Build the Augraphy pipeline once per worker process and cache it in a module-level global."""
    global _worker_pipeline
    _worker_pipeline = _make_pipeline()


@contextmanager
def _suppress_c_stderr():
    """Redirect the C-level file descriptor 2 to /dev/null for the duration of the block.

    Python's redirect_stderr only covers sys.stderr; C extensions (libpng, OpenCV) write
    directly to fd 2. Duplicating and replacing the raw fd silences those as well.
    """
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        with redirect_stderr(open(os.devnull, "w")):
            yield
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)


def _process_image(args: tuple) -> tuple:
    """
    Degrade a single image using the process-local pipeline and write the result to disk.

    The pipeline is constructed once per worker process by the pool initializer,
    not once per image, eliminating the dominant source of per-call overhead.
    Returns ``(filename, True)`` on success or ``(filename, False, error_msg)`` on
    failure; never raises so the caller always receives a usable result.
    """
    src_str, dst_str = args
    src, dst = Path(src_str), Path(dst_str)
    try:
        pil_img = Image.open(src)
        pil_img.load()  # force full decode now so corrupt files raise a clean Python exception
        original_dpi = pil_img.info.get("dpi", (300, 300))
        cv2_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR).astype(np.uint8)

        with _suppress_c_stderr():
            data = _worker_pipeline(cv2_img)
        noisy = (data["output"] if isinstance(data, dict) else data).astype(np.uint8)

        out_pil = Image.fromarray(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
        out_pil.save(str(dst), dpi=original_dpi, quality=85, subsampling=0)
        return src.name, True
    except Exception as exc:
        return src.name, False, str(exc)


def main(cleaned_dir: str, shabby_dir: str, max_workers: int = 8) -> None:
    """
    Discover all images in *cleaned_dir*, skip those whose output already
    exists in *shabby_dir* (resume support), and apply the degradation
    pipeline to the remainder using *max_workers* parallel processes.

    Progress is tracked purely by output-file presence: re-running the
    script after an interruption will only process the missing outputs.
    """
    src_root = Path(cleaned_dir)
    dst_root = Path(shabby_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    logger = _setup_logging(dst_root / "degradation.log")

    all_images = sorted(p for p in src_root.iterdir() if p.suffix.lower() in _VALID_EXTS)
    pending = [
        (str(src), str(dst_root / src.name))
        for src in all_images
        if not (dst_root / src.name).exists()
    ]

    skipped = len(all_images) - len(pending)
    logger.info(
        "Discovered %d image(s) | already done: %d | pending: %d",
        len(all_images), skipped, len(pending),
    )

    if not pending:
        print("All images already degraded.")
        return

    failed = 0
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as pool:
        with tqdm(total=len(pending), unit="img", desc="Degrading") as bar:
            for result in pool.map(_process_image, pending, chunksize=4):
                name, ok = result[0], result[1]
                if ok:
                    logger.debug("OK: %s", name)
                else:
                    failed += 1
                    logger.error("FAILED: %s — %s", name, result[2] if len(result) > 2 else "unknown")
                bar.update(1)

    logger.info("Finished — %d succeeded, %d failed.", len(pending) - failed, failed)
    print(f"Done. {len(pending) - failed}/{len(pending)} images degraded.")


if __name__ == "__main__":
    main(
        cleaned_dir="/home/ramachandra/Desktop/temp_project/images/train/train_cleaned",
        shabby_dir="/home/ramachandra/Desktop/temp_project/images/train/train_shabby",
    )
