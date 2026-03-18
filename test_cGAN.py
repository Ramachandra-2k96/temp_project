import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys
from torchvision.utils import save_image
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.signal import convolve2d

# Local imports
from models.cGAN import cGAN
from dataset import VintageDocumentDataset

# Try importing standard metrics
try:
    from torchmetrics.functional.image import peak_signal_noise_ratio as psnr
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
except ImportError:
    print("torchmetrics not found. Please install it for accurate metrics.")
    sys.exit(1)

# --- Configuration ---
ROOT_DIR       = "/home/ramachandra/Downloads/TCS_Docs/DirtyDoc/denoising-shabby-pages"
CHECKPOINT_PATH = "checkpoints/cGAN/latest.pth"
OUTPUT_DIR     = "test_results/cGAN"
IMG_SIZE       = (512, 512)  # resize dataset images to this resolution
PATCH_SIZE     = 256         # 512/256 = 2x2 = 4 patches per image
BATCH_SIZE     = 1
NUM_WORKERS    = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _calc_binarization_metrics(pred_np, gt_np, threshold=0.5):
    """
    Compute DIBCO binarization metrics. text=1 (black in original), bg=0 (white in original).
    Input arrays should be in range [0, 1].
    """
    pred_bin = (pred_np < threshold).astype(np.uint8)
    gt_bin = (gt_np < threshold).astype(np.uint8)
    
    TP = np.sum((pred_bin == 1) & (gt_bin == 1))
    FP = np.sum((pred_bin == 1) & (gt_bin == 0))
    FN = np.sum((pred_bin == 0) & (gt_bin == 1))
    TN = np.sum((pred_bin == 0) & (gt_bin == 0))
    
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    FM = 2 * precision * recall / (precision + recall + 1e-8)
    
    NR_FN = FN / (FN + TP + 1e-8)
    NR_FP = FP / (FP + TN + 1e-8)
    NRM = (NR_FN + NR_FP) / 2.0
    
    H, W = gt_bin.shape
    blk_h, blk_w = H // 8, W // 8
    NU = 1
    if blk_h > 0 and blk_w > 0:
        gt_trunc = gt_bin[:blk_h*8, :blk_w*8]
        blocks = gt_trunc.reshape(blk_h, 8, blk_w, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        NU = np.sum(np.min(blocks, axis=1) != np.max(blocks, axis=1))
    if NU == 0: NU = 1
        
    wm = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            if i == 2 and j == 2: continue
            wm[i, j] = 1.0 / np.sqrt((i - 2)**2 + (j - 2)**2)
    wm = wm / np.sum(wm)
    
    conv = convolve2d(gt_bin, wm, mode='same', boundary='symm')
    dist_map = gt_bin * (1 - conv) + (1 - gt_bin) * conv
    
    diff = pred_bin ^ gt_bin
    DRD = np.sum(dist_map * diff) / float(NU)
    
    return FM * 100.0, NRM * 100.0, DRD

def _patchify(t: torch.Tensor, patch: int = PATCH_SIZE) -> torch.Tensor:
    """[B, C, H, W] -> [B*gh*gw, C, patch, patch]"""
    B, C, H, W = t.shape
    gh, gw = H // patch, W // patch
    return (
        t.reshape(B, C, gh, patch, gw, patch)
         .permute(0, 2, 4, 1, 3, 5)
         .contiguous()
         .view(B * gh * gw, C, patch, patch)
    )


def _unpatchify(t: torch.Tensor, B: int, patch: int = PATCH_SIZE) -> torch.Tensor:
    """[B*gh*gw, C, patch, patch] -> [B, C, gh*patch, gw*patch]"""
    n  = t.shape[0] // B
    gh = gw = int(n ** 0.5)
    C  = t.shape[1]
    return (
        t.view(B, gh, gw, C, patch, patch)
         .permute(0, 3, 1, 4, 2, 5)
         .contiguous()
         .view(B, C, gh * patch, gw * patch)
    )


def _save_comparison(
    noisy_t: torch.Tensor,
    fake_t: torch.Tensor,
    clean_t: torch.Tensor,
    save_path: str,
    psnr_val: float = 0.0,
    ssim_val: float = 0.0,
    fm_val: float = 0.0,
    nrm_val: float = 0.0,
    drd_val: float = 0.0,
    gap: int = 40,
    border: int = 6,
    header_h: int = 90,
    footer_h: int = 60,
    bg_color: tuple = (30, 30, 30),
    label_color: tuple = (230, 230, 230),
    border_color: tuple = (80, 80, 80),
) -> None:
    """Build a single side-by-side comparison PNG with headings and metric footer."""

    def to_pil(t: torch.Tensor) -> Image.Image:
        arr = (t.squeeze(0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")

    imgs = [to_pil(noisy_t), to_pil(fake_t), to_pil(clean_t)]
    labels = ["Input (Noisy)", "Output (Restored)", "Target (Clean)"]
    img_w, img_h = imgs[0].size  # 1024 x 1024

    n = len(imgs)
    total_w = n * img_w + (n + 1) * gap + 2 * n * border
    total_h = header_h + img_h + 2 * border + gap + footer_h

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    # Try to load a clean system font; fall back to default
    try:
        title_font  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 42)
        metric_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except OSError:
        title_font = metric_font = ImageFont.load_default()

    for i, (img, label) in enumerate(zip(imgs, labels)):
        x0 = gap + i * (img_w + gap + 2 * border)
        y0 = header_h

        # Coloured border rect
        draw.rectangle([x0 - border, y0 - border,
                         x0 + img_w + border, y0 + img_h + border],
                        outline=border_color, width=border)

        canvas.paste(img, (x0, y0))

        # Heading centred above each image
        bbox = draw.textbbox((0, 0), label, font=title_font)
        text_w = bbox[2] - bbox[0]
        text_x = x0 + (img_w - text_w) // 2
        text_y = (header_h - (bbox[3] - bbox[1])) // 2
        draw.text((text_x, text_y), label, fill=label_color, font=title_font)

    # Footer with metrics
    footer_y = header_h + img_h + 2 * border + gap // 2
    metric_text = f"PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f} | F-Measure: {fm_val:.2f}% | NRM (x10^-2): {nrm_val:.2f} | DRD: {drd_val:.2f}"
    bbox = draw.textbbox((0, 0), metric_text, font=metric_font)
    mx = (total_w - (bbox[2] - bbox[0])) // 2
    draw.text((mx, footer_y), metric_text, fill=(180, 220, 180), font=metric_font)

    canvas.save(save_path)


def test():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Dataset
    test_ds = VintageDocumentDataset(root_dir=ROOT_DIR, split="test", image_size=IMG_SIZE)
    
    if len(test_ds) == 0:
        print("Error: Test dataset is empty.")
        return

    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    print(f"Test size: {len(test_ds)}")

    # 2. Model
    model = cGAN(in_ch=1, out_ch=1).to(device)
    
    # 3. Load Checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        print(f"Loading checkpoint from {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Loaded checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")
    else:
        print(f"Error: Checkpoint not found at {CHECKPOINT_PATH}")
        return

    model.eval()
    
    total_psnr = 0
    total_ssim = 0
    total_fm = 0
    total_nrm = 0
    total_drd = 0
    count = 0
    
    loop = tqdm(test_loader, desc="Testing")
    
    with torch.no_grad():
        for idx, (noisy, clean) in enumerate(loop):
            B = noisy.shape[0]
            noisy = noisy.to(device)
            clean = clean.to(device)

            patches_out = model.G(_patchify(noisy))
            fake_clean = _unpatchify(patches_out, B)

            # Unnormalize [-1, 1] -> [0, 1] for metrics and saving
            fake_clean_01 = torch.clamp((fake_clean + 1) / 2, 0, 1)
            clean_01 = torch.clamp((clean + 1) / 2, 0, 1)
            noisy_01 = torch.clamp((noisy + 1) / 2, 0, 1)
            
            val_psnr = psnr(fake_clean_01, clean_01, data_range=1.0)
            val_ssim = ssim(fake_clean_01, clean_01, data_range=1.0)
            
            # Compute advanced binarization metrics
            pred_np = fake_clean_01[0, 0].cpu().numpy()
            gt_np = clean_01[0, 0].cpu().numpy()
            fm_val, nrm_val, drd_val = _calc_binarization_metrics(pred_np, gt_np)
            
            total_psnr += val_psnr.item()
            total_ssim += val_ssim.item()
            total_fm += fm_val
            total_nrm += nrm_val
            total_drd += drd_val
            count += 1
            
            # Save neat comparison grid (first 50)
            if idx < 50:
                _save_comparison(
                    noisy_01[0], fake_clean_01[0], clean_01[0],
                    os.path.join(OUTPUT_DIR, f"test_{idx:04d}_comparison.png"),
                    psnr_val=val_psnr.item(), ssim_val=val_ssim.item(),
                    fm_val=fm_val, nrm_val=nrm_val, drd_val=drd_val
                )
                
    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    avg_fm = total_fm / count
    avg_nrm = total_nrm / count
    avg_drd = total_drd / count
    
    print(f"\n" + "="*60)
    print(f"FINAL RESULTS FOR ENTIRE TEST DATASET ({count} images)")
    print(f"="*60)
    print(f"  PSNR (dB)    : {avg_psnr:.2f}")
    print(f"  SSIM         : {avg_ssim:.4f}")
    print(f"  F-Measure (%): {avg_fm:.2f}")
    print(f"  NRM (x10^-2) : {avg_nrm:.2f}")
    print(f"  DRD          : {avg_drd:.2f}")
    print(f"="*60)
    
    print(f"Saved sample comparison grids to {OUTPUT_DIR}")

if __name__ == "__main__":
    test()
