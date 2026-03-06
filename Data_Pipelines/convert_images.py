"""
convert_images.py

Multi-threaded PDF-to-JPEG pipeline with resume support, progress logging,
and background-dominance filtering. Skips already-completed PDFs on re-runs,
trims the first/last two pages of every PDF, and discards any page whose
content is dominated by its background colour (detected via corner sampling).
All surviving pages are saved as ``<pdf_stem>_<page_num>.jpg`` at JPEG quality 85.
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image
from tqdm import tqdm


def _setup_logging(log_path: Path) -> logging.Logger:
    """Attach a DEBUG-level file handler and a WARNING-level stderr handler to a named logger."""
    logger = logging.getLogger("pdf_converter")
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


def _load_progress(progress_file: Path) -> set:
    """Return the set of PDF filenames recorded as fully completed in the progress JSON."""
    if progress_file.exists():
        with open(progress_file) as f:
            return set(json.load(f).get("completed", []))
    return set()


def _save_progress(progress_file: Path, completed: set) -> None:
    """Write the completed-PDF set to disk atomically via a temporary file swap."""
    tmp = progress_file.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump({"completed": sorted(completed)}, f, indent=2)
    tmp.replace(progress_file)


def _is_background_dominated(image: Image.Image, threshold: float = 0.82) -> bool:
    """
    Return True when the image content is dominated by its background colour.

    Strategy: downsample to 128×128, read the four corner pixels to estimate
    the background colour (median), then compute the fraction of pixels whose
    L2-RGB distance from that colour is below 35. Any solid-colour background
    (white, cream, blue, grey, …) is detected this way without hard-coding a
    specific hue. The downsampling makes the check fast regardless of the
    original page resolution.
    """
    small = np.asarray(image.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    corners = small[[0, 0, -1, -1], [0, -1, 0, -1]]
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(small - bg, axis=2)
    return float(np.mean(dist < 35.0)) > threshold


def _process_single_pdf(pdf_path: Path, output_dir: Path, logger: logging.Logger) -> str:
    """
    Render eligible pages of one PDF one at a time to keep RAM flat.

    Page count is obtained via ``pdfinfo`` (no pixel data loaded). Each
    eligible page is rendered independently with ``first_page``/``last_page``
    so only a single PIL image lives in memory at once. First and last two
    pages are skipped; background-dominated pages are discarded. Surviving
    pages are written as ``<stem>_<1-based page index>.jpg`` at quality 85.
    """
    try:
        info = pdfinfo_from_path(str(pdf_path))
        total = info["Pages"]
    except Exception as exc:
        logger.error("pdfinfo failed for %s: %s", pdf_path.name, exc)
        raise

    if total <= 4:
        logger.warning("%s has only %d page(s); nothing remains after trimming.", pdf_path.name, total)
        return pdf_path.name

    stem = pdf_path.stem
    saved = 0
    for idx in range(total):
        if idx < 2 or idx >= total - 2:
            continue
        page_num = idx + 1
        try:
            images = convert_from_path(
                str(pdf_path), dpi=150, fmt="RGB",
                first_page=page_num, last_page=page_num,
            )
            page = images[0]
        except Exception as exc:
            logger.error("Render failed on page %d of %s: %s", page_num, pdf_path.name, exc)
            continue

        if _is_background_dominated(page):
            logger.debug("bg-dominated — skipped page %d of %s", page_num, pdf_path.name)
            del page
            continue

        out_path = output_dir / f"{stem}_{page_num}.jpg"
        page.save(str(out_path), format="JPEG", quality=85, optimize=True)
        del page
        saved += 1

    logger.info("%s → %d image(s) saved (PDF had %d pages).", pdf_path.name, saved, total)
    return pdf_path.name


def main(pdf_dir: str, output_dir: str, max_workers: int = 4) -> None:
    """
    Discover PDFs in *pdf_dir*, skip those already recorded as completed,
    and convert the rest concurrently using up to *max_workers* threads.

    Progress is written to ``<output_dir>/progress.json`` after every PDF
    completes, enabling the run to be safely interrupted and resumed without
    re-converting finished PDFs. Detailed logs are written to
    ``<output_dir>/convert_images.log``.
    """
    pdf_root = Path(pdf_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    progress_file = out_root / "progress.json"
    log_file = out_root / "convert_images.log"

    logger = _setup_logging(log_file)
    completed = _load_progress(progress_file)

    all_pdfs = sorted(pdf_root.glob("*.pdf"))
    pending = [p for p in all_pdfs if p.name not in completed]

    logger.info(
        "Discovered %d PDF(s) — %d already done, %d pending.",
        len(all_pdfs), len(completed), len(pending),
    )

    if not pending:
        print("All PDFs already processed.")
        return

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_process_single_pdf, p, out_root, logger): p for p in pending}
        with tqdm(total=len(pending), unit="pdf", desc="Converting") as bar:
            for future in as_completed(futures):
                pdf = futures[future]
                try:
                    completed.add(future.result())
                    _save_progress(progress_file, completed)
                except Exception as exc:
                    logger.error("Unhandled error for %s: %s", pdf.name, exc)
                finally:
                    bar.update(1)

    logger.info("Pipeline finished — %d/%d PDFs completed.", len(completed), len(all_pdfs))
    print(f"Done. {len(completed)}/{len(all_pdfs)} PDFs processed.")


if __name__ == "__main__":
    main(
        pdf_dir="/home/ramachandra/Desktop/temp_project/pdfs",
        output_dir="/home/ramachandra/Desktop/temp_project/images/train/train_cleaned",
    )
