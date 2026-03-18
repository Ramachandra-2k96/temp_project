"""
finetune_benchmark.py

Fine-tune the pretrained cGAN on DIBCO-style benchmark datasets, then evaluate.

Training : load images at IMG_SIZE×IMG_SIZE, extract N_PATCHES random 256×256 crops.
           G is frozen for the first WARMUP_D_EPOCHS epochs so D can stabilise first.
Evaluation: patchify both shabby and GT into 256×256 tiles, run G, reassemble.
            PSNR  — from aggregate MSE across all test pixels (not mean of per-image dB).
            SSIM  — mean over test images.
            FM/NRM — from aggregate TP/FP/FN/TN counts across all test images.
            DRD   — aggregate weighted error / aggregate NU across all test images.

Usage:
    python finetune_benchmark.py [--epochs 50] [--lr 5e-5] [--checkpoint checkpoints/cGAN/best.pth]
"""

import os
import sys
import csv
import argparse
import random
from datetime import datetime

import numpy as np
from scipy.signal import convolve2d
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from models.cGAN import cGAN
from training_utils import ssim_loss, stroke_aware_loss

try:
    from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim
except ImportError:
    print("torchmetrics not found.  pip install torchmetrics")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARCHIVE_BASE    = "/home/ramachandra/Downloads/archive"
CKPT_DEFAULT    = "checkpoints/cGAN/best.pth"
LOG_FILE        = "logs/benchmark_metrics.csv"
CKPT_OUT_DIR    = "checkpoints/benchmark"

IMG_SIZE        = 1024
PATCH_SIZE      = 256
N_PATCHES       = 12
WARMUP_D_EPOCHS = 10    # G is frozen; only D trains during these epochs

LAMBDA_L1       = 25.0
LAMBDA_EDGE     = 10.0
LAMBDA_SSIM     = 12.0
LAMBDA_STROKE   = 12.0
NUM_WORKERS     = 4

_D_PATCH_SIZE   = 16
D_NUM_PATCHES   = (PATCH_SIZE // _D_PATCH_SIZE) ** 2   # 256

DATASETS = [
    "DIBCO 2009", "DIBCO 2011", "DIBCO 2013", "DIBCO 2017", "DIBCO 2019",
    "H-DIBCO 2010", "H-DIBCO 2012", "H-DIBCO 2014", "H-DIBCO 2016", "H-DIBCO 2018",
    "Bickley diary", "CMATERdb 6", "ISOS Bleed-Through", "Nabuco", "PHIBD",
]

device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = device.type == "cuda"

IMG_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg",
            ".PNG", ".BMP", ".TIF", ".TIFF", ".JPG", ".JPEG"}

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _find_gt_file(gt_dir: str, stem: str):
    gt_basenames = {os.path.splitext(f)[0]: f for f in os.listdir(gt_dir)
                    if os.path.splitext(f)[1] in IMG_EXTS}
    for candidate in (f"{stem}_GT", f"{stem}_gt", stem):
        if candidate in gt_basenames:
            return os.path.join(gt_dir, gt_basenames[candidate])
    for base, fname in gt_basenames.items():
        if base.lower().startswith(stem.lower() + "_"):
            return os.path.join(gt_dir, fname)
    return None


class BenchmarkDataset(Dataset):
    def __init__(self, root: str, split: str):
        img_dir = os.path.join(root, split, "IMG")
        gt_dir  = os.path.join(root, split, "GT")
        if not os.path.isdir(img_dir) or not os.path.isdir(gt_dir):
            self.pairs = []
            return
        pairs = []
        for fname in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(fname)
            if ext not in IMG_EXTS:
                continue
            gt_path = _find_gt_file(gt_dir, stem)
            if gt_path:
                pairs.append((os.path.join(img_dir, fname), gt_path))
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def _load(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        t   = torch.from_numpy(np.array(img, dtype=np.float32) / 127.5 - 1.0)
        return t.unsqueeze(0)

    def __getitem__(self, idx):
        img_path, gt_path = self.pairs[idx]
        return self._load(img_path), self._load(gt_path)


# ---------------------------------------------------------------------------
# Patch helpers
# ---------------------------------------------------------------------------

def _patchify(t: torch.Tensor, patch: int = PATCH_SIZE) -> torch.Tensor:
    B, C, H, W = t.shape
    gh, gw = H // patch, W // patch
    return (
        t.reshape(B, C, gh, patch, gw, patch)
         .permute(0, 2, 4, 1, 3, 5)
         .contiguous()
         .view(B * gh * gw, C, patch, patch)
    )


def _random_crop_patches(noisy: torch.Tensor, clean: torch.Tensor,
                          patch_size: int = PATCH_SIZE,
                          n_patches: int = N_PATCHES) -> tuple:
    B, C, H, W = noisy.shape
    noisy_out, clean_out = [], []
    for b in range(B):
        for _ in range(n_patches):
            y = random.randint(0, H - patch_size)
            x = random.randint(0, W - patch_size)
            n_crop = noisy[b:b+1, :, y:y+patch_size, x:x+patch_size]
            c_crop = clean[b:b+1, :, y:y+patch_size, x:x+patch_size]
            if random.random() > 0.5:
                n_crop = torch.flip(n_crop, dims=[3])
                c_crop = torch.flip(c_crop, dims=[3])
            if random.random() > 0.5:
                n_crop = torch.flip(n_crop, dims=[2])
                c_crop = torch.flip(c_crop, dims=[2])
            k = random.randint(0, 3)
            if k > 0:
                n_crop = torch.rot90(n_crop, k, dims=[2, 3])
                c_crop = torch.rot90(c_crop, k, dims=[2, 3])
            noisy_out.append(n_crop)
            clean_out.append(c_crop)
    return torch.cat(noisy_out, dim=0), torch.cat(clean_out, dim=0)


# ---------------------------------------------------------------------------
# Visual result helper
# ---------------------------------------------------------------------------

def _save_result(img_pil: Image.Image, gt_pil: Image.Image,
                 pred_arr: np.ndarray, out_path: str):
    from PIL import ImageDraw, ImageFont
    pred_pil = Image.fromarray((pred_arr * 255).astype(np.uint8))
    W, H     = img_pil.size
    gap, lbl_h = 10, 28
    canvas   = Image.new("L", (W * 3 + gap * 2, H + lbl_h), color=30)
    draw     = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    for col, (panel, label) in enumerate([
        (img_pil,  "Input"),
        (gt_pil,   "Ground Truth"),
        (pred_pil, "Prediction"),
    ]):
        x = col * (W + gap)
        canvas.paste(panel.resize((W, H), Image.BICUBIC), (x, lbl_h))
        draw.text((x + W // 2, 4), label, fill=220, font=font, anchor="mt")
    canvas.save(out_path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

# DRD weight matrix (built once)
_wm = np.zeros((5, 5))
for _i in range(5):
    for _j in range(5):
        if _i == 2 and _j == 2:
            continue
        _wm[_i, _j] = 1.0 / np.sqrt((_i - 2) ** 2 + (_j - 2) ** 2)
_wm /= _wm.sum()


def evaluate(model, dataset_root: str, out_dir: str = None):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    img_dir = os.path.join(dataset_root, "test", "IMG")
    gt_dir  = os.path.join(dataset_root, "test", "GT")
    if not os.path.isdir(img_dir) or not os.path.isdir(gt_dir):
        print("    Test split not found.")
        return {"psnr": 0.0, "ssim": 0.0, "fm": 0.0, "nrm": 0.0, "drd": 0.0}

    test_pairs = []
    for fname in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(fname)
        if ext not in IMG_EXTS:
            continue
        gt_path = _find_gt_file(gt_dir, stem)
        if gt_path:
            test_pairs.append((os.path.join(img_dir, fname), gt_path))

    if not test_pairs:
        print("    No test pairs found.")
        return {"psnr": 0.0, "ssim": 0.0, "fm": 0.0, "nrm": 0.0, "drd": 0.0}

    model.eval()
    P      = PATCH_SIZE
    grid_n = IMG_SIZE // P

    # Accumulators for aggregate metrics
    total_sse    = 0.0
    total_pixels = 0
    ssim_sum     = 0.0
    agg_TP = agg_FP = agg_FN = agg_TN = 0.0
    agg_drd_num  = 0.0
    agg_NU       = 0

    for img_path, gt_path in tqdm(test_pairs, desc="  Testing", leave=False):
        img_pil = Image.open(img_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        gt_pil  = Image.open(gt_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        img_t = torch.from_numpy(
            np.array(img_pil, dtype=np.float32) / 127.5 - 1.0
        ).unsqueeze(0).unsqueeze(0)
        gt_t = torch.from_numpy(
            np.array(gt_pil, dtype=np.float32) / 127.5 - 1.0
        ).unsqueeze(0).unsqueeze(0)

        shabby_patches = _patchify(img_t, P).to(device)
        gt_patches     = _patchify(gt_t,  P).to(device)

        with torch.no_grad():
            pred_patches = model.G(shabby_patches)

        pred_01 = torch.clamp((pred_patches + 1) / 2, 0, 1)
        gt_01   = torch.clamp((gt_patches   + 1) / 2, 0, 1)

        # PSNR — accumulate raw SSE and pixel count; log applied once at the end
        total_sse    += torch.sum((pred_01 - gt_01) ** 2).item()
        total_pixels += pred_01.numel()

        # SSIM — mean over image's patches then sum for final average
        ssim_sum += tm_ssim(pred_01, gt_01, data_range=1.0).item()

        # Reassemble binary full image for spatial metrics
        pred_bin = (pred_01 >= 0.5).squeeze(1).cpu().numpy().astype(np.uint8)
        gt_bin   = (gt_01   >= 0.5).squeeze(1).cpu().numpy().astype(np.uint8)

        pred_full = np.zeros((grid_n * P, grid_n * P), dtype=np.uint8)
        gt_full   = np.zeros((grid_n * P, grid_n * P), dtype=np.uint8)
        for idx in range(grid_n * grid_n):
            r, c = divmod(idx, grid_n)
            pred_full[r*P:(r+1)*P, c*P:(c+1)*P] = pred_bin[idx]
            gt_full[r*P:(r+1)*P,   c*P:(c+1)*P] = gt_bin[idx]

        # FM / NRM — accumulate confusion matrix (foreground = black = 0)
        pred_fg = (pred_full == 0).astype(np.float64)
        gt_fg   = (gt_full   == 0).astype(np.float64)
        agg_TP += np.sum((pred_fg == 1) & (gt_fg == 1))
        agg_FP += np.sum((pred_fg == 1) & (gt_fg == 0))
        agg_FN += np.sum((pred_fg == 0) & (gt_fg == 1))
        agg_TN += np.sum((pred_fg == 0) & (gt_fg == 0))

        # DRD — accumulate weighted pixel error and non-uniform block count
        H, W = gt_fg.shape
        blk_h, blk_w = H // 8, W // 8
        NU = 1
        if blk_h > 0 and blk_w > 0:
            blocks = (gt_fg[:blk_h*8, :blk_w*8].astype(np.uint8)
                      .reshape(blk_h, 8, blk_w, 8)
                      .transpose(0, 2, 1, 3)
                      .reshape(-1, 64))
            NU = max(1, int(np.sum(np.min(blocks, axis=1) != np.max(blocks, axis=1))))
        agg_NU += NU
        conv     = convolve2d(gt_fg, _wm, mode='same', boundary='symm')
        dist_map = gt_fg * (1 - conv) + (1 - gt_fg) * conv
        diff     = pred_fg.astype(np.uint8) ^ gt_fg.astype(np.uint8)
        agg_drd_num += float(np.sum(dist_map * diff))

        if out_dir:
            pred_arr = np.zeros((grid_n * P, grid_n * P), dtype=np.float32)
            pred_np  = pred_01.squeeze(1).cpu().float().numpy()
            for idx in range(grid_n * grid_n):
                r, c = divmod(idx, grid_n)
                pred_arr[r*P:(r+1)*P, c*P:(c+1)*P] = pred_np[idx]
            stem_name = os.path.splitext(os.path.basename(img_path))[0]
            _save_result(img_pil, gt_pil, pred_arr,
                         os.path.join(out_dir, f"{stem_name}_comparison.png"))

    # --- Aggregate metric computation ---
    agg_mse  = total_sse / total_pixels if total_pixels > 0 else 1e-10
    psnr_val = float(10 * np.log10(1.0 / agg_mse)) if agg_mse > 0 else 100.0
    ssim_val = float(ssim_sum / len(test_pairs))

    precision = agg_TP / (agg_TP + agg_FP + 1e-8)
    recall    = agg_TP / (agg_TP + agg_FN + 1e-8)
    fm_val    = float(2 * precision * recall / (precision + recall + 1e-8))

    nr_fn   = agg_FN / (agg_FN + agg_TP + 1e-8)
    nr_fp   = agg_FP / (agg_FP + agg_TN + 1e-8)
    nrm_val = float((nr_fn + nr_fp) / 2.0)

    drd_val = float(agg_drd_num / agg_NU) if agg_NU > 0 else 0.0

    return {"psnr": psnr_val, "ssim": ssim_val, "fm": fm_val, "nrm": nrm_val, "drd": drd_val}


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def set_requires_grad(module, requires_grad: bool):
    for param in module.parameters():
        param.requires_grad = requires_grad


def finetune(model, dataset_root: str, ds_name: str, epochs: int, lr: float):
    ds = BenchmarkDataset(dataset_root, "train")
    if len(ds) == 0:
        print("    No training images found – skipping fine-tune.")
        return

    loader = DataLoader(ds, batch_size=1, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=True)

    total_steps_D = epochs * len(loader)
    total_steps_G = max(1, (epochs - WARMUP_D_EPOCHS) * len(loader))

    opt_G = optim.AdamW([
        {'params': model.G.backbone.parameters(), 'lr': lr * 0.5},
        {'params': [p for n, p in model.G.named_parameters() if 'backbone' not in n], 'lr': lr}
    ], betas=(0.5, 0.999), weight_decay=1e-4)
    opt_D = optim.AdamW(model.D.parameters(), lr=lr,
                        betas=(0.5, 0.999), weight_decay=1e-4)

    scheduler_G = optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=total_steps_G, eta_min=1e-7)
    scheduler_D = optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=total_steps_D, eta_min=1e-7)

    criterion_L1 = nn.L1Loss()
    scaler_G = GradScaler("cuda") if USE_AMP else None
    scaler_D = GradScaler("cuda") if USE_AMP else None

    best_psnr = -1.0
    ds_ckpt_dir = os.path.join(CKPT_OUT_DIR, ds_name.replace(" ", "_"))
    os.makedirs(ds_ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ds_ckpt_dir, "best_finetuned.pth")

    for epoch in range(1, epochs + 1):
        warming_up = epoch <= WARMUP_D_EPOCHS
        set_requires_grad(model.G, not warming_up)

        model.train()
        g_tot = d_tot = 0.0
        
        ep_sse = 0.0
        ep_pixels = 0
        ep_ssim_sum = 0.0
        ep_TP = ep_FP = ep_FN = ep_TN = 0.0
        ep_drd_num = 0.0
        ep_NU = 0
        ep_steps = 0

        loop = tqdm(loader, desc=f"    Epoch {epoch}/{epochs}", leave=False)
        for noisy_orig, clean_orig in loop:
            noisy_orig = noisy_orig.to(device)
            clean_orig = clean_orig.to(device)

            noisy, clean = _random_crop_patches(noisy_orig, clean_orig)
            B = noisy.shape[0]

            # --- Discriminator ---
            opt_D.zero_grad()
            with autocast("cuda", enabled=USE_AMP):
                with torch.no_grad():
                    fake_D = model.G(noisy)

                real_in = torch.cat((noisy, clean),           dim=1)
                fake_in = torch.cat((noisy, fake_D.detach()), dim=1)

                ratio     = 0.3 + torch.rand(1).item() * 0.2
                n_fake    = int(D_NUM_PATCHES * ratio)
                mask_patch = torch.zeros(B, D_NUM_PATCHES, device=device)
                for b in range(B):
                    mask_patch[b, torch.randperm(D_NUM_PATCHES, device=device)[:n_fake]] = 1.0

                d_logits = model.D(real_in, fake_in, mask_patch)
                loss_D   = nn.functional.binary_cross_entropy_with_logits(
                    d_logits.squeeze(-1), mask_patch)

            if USE_AMP:
                scaler_D.scale(loss_D).backward()
                scaler_D.unscale_(opt_D)
                torch.nn.utils.clip_grad_norm_(model.D.parameters(), 1.0)
                scaler_D.step(opt_D)
                scaler_D.update()
            else:
                loss_D.backward()
                torch.nn.utils.clip_grad_norm_(model.D.parameters(), 1.0)
                opt_D.step()

            # --- Generator (skipped during D warm-up) ---
            g_val = 0.0
            if not warming_up:
                opt_G.zero_grad()
                with autocast("cuda", enabled=USE_AMP):
                    fake    = model.G(noisy)
                    real_in = torch.cat((noisy, clean), dim=1)
                    fake_in = torch.cat((noisy, fake),  dim=1)

                    mask_G    = torch.ones(B,  D_NUM_PATCHES, device=device)
                    target_G  = torch.zeros(B, D_NUM_PATCHES, device=device)
                    d_logits_G = model.D(real_in, fake_in, mask_G)
                    loss_G_GAN = nn.functional.binary_cross_entropy_with_logits(
                        d_logits_G.squeeze(-1), target_G)

                    loss_G_L1 = criterion_L1(fake, clean) * LAMBDA_L1

                    with torch.no_grad():
                        dx       = torch.abs(clean[:, :, :, 1:] - clean[:, :, :, :-1])
                        dy       = torch.abs(clean[:, :, 1:, :] - clean[:, :, :-1, :])
                        dx       = nn.functional.pad(dx, (0, 1, 0, 0))
                        dy       = nn.functional.pad(dy, (0, 0, 0, 1))
                        edge_map = torch.clamp(dx + dy, 0.0, 1.0)

                    loss_G_edges  = torch.mean(torch.abs(fake - clean) * edge_map) * LAMBDA_EDGE
                    fake_01       = torch.clamp((fake  + 1) / 2, 0, 1)
                    clean_01      = torch.clamp((clean + 1) / 2, 0, 1)
                    loss_G_SSIM   = ssim_loss(fake_01, clean_01) * LAMBDA_SSIM
                    loss_G_stroke = stroke_aware_loss(fake, clean) * LAMBDA_STROKE
                    loss_G        = loss_G_GAN + loss_G_L1 + loss_G_edges + loss_G_SSIM + loss_G_stroke

                if USE_AMP:
                    scaler_G.scale(loss_G).backward()
                    scaler_G.unscale_(opt_G)
                    torch.nn.utils.clip_grad_norm_(model.G.parameters(), 1.0)
                    scaler_G.step(opt_G)
                    scaler_G.update()
                else:
                    loss_G.backward()
                    torch.nn.utils.clip_grad_norm_(model.G.parameters(), 1.0)
                    opt_G.step()

                g_val  = loss_G.item()
                g_tot += g_val
                
                with torch.no_grad():
                    ep_sse += torch.sum((fake_01 - clean_01) ** 2).item()
                    ep_pixels += fake_01.numel()
                    ep_ssim_sum += tm_ssim(fake_01, clean_01, data_range=1.0).item()
                    ep_steps += 1
                    
                    fake_bin = (fake_01 >= 0.5).squeeze(1).cpu().numpy().astype(np.uint8)
                    clean_bin = (clean_01 >= 0.5).squeeze(1).cpu().numpy().astype(np.uint8)
                    pred_fg = (fake_bin == 0).astype(np.float64)
                    gt_fg = (clean_bin == 0).astype(np.float64)
                    
                    ep_TP += np.sum((pred_fg == 1) & (gt_fg == 1))
                    ep_FP += np.sum((pred_fg == 1) & (gt_fg == 0))
                    ep_FN += np.sum((pred_fg == 0) & (gt_fg == 1))
                    ep_TN += np.sum((pred_fg == 0) & (gt_fg == 0))
                    
                    for p_idx in range(B):
                        g_fg_p = gt_fg[p_idx]
                        p_fg_p = pred_fg[p_idx]
                        H_p, W_p = g_fg_p.shape
                        blk_h, blk_w = H_p // 8, W_p // 8
                        NU = 1
                        if blk_h > 0 and blk_w > 0:
                            blocks = (g_fg_p[:blk_h*8, :blk_w*8].astype(np.uint8)
                                      .reshape(blk_h, 8, blk_w, 8)
                                      .transpose(0, 2, 1, 3)
                                      .reshape(-1, 64))
                            NU = max(1, int(np.sum(np.min(blocks, axis=1) != np.max(blocks, axis=1))))
                        ep_NU += NU
                        conv = convolve2d(g_fg_p, _wm, mode='same', boundary='symm')
                        dist_map = g_fg_p * (1 - conv) + (1 - g_fg_p) * conv
                        diff_p = p_fg_p.astype(np.uint8) ^ g_fg_p.astype(np.uint8)
                        ep_drd_num += float(np.sum(dist_map * diff_p))

            d_tot += loss_D.item()
            loop.set_postfix(G=f"{g_val:.3f}", D=f"{loss_D.item():.3f}")

            scheduler_D.step()
            if not warming_up:
                scheduler_G.step()

        tag = " [D warmup]" if warming_up else ""
        msg = f"    Epoch {epoch}/{epochs}{tag}  D={d_tot/len(loader):.4f}"
        
        if not warming_up:
            msg += f"  G={g_tot/len(loader):.4f}"
            
            agg_mse = ep_sse / ep_pixels if ep_pixels > 0 else 1e-10
            psnr_val = float(10 * np.log10(1.0 / agg_mse)) if agg_mse > 0 else 100.0
            ssim_val = float(ep_ssim_sum / ep_steps) if ep_steps > 0 else 0.0
            
            precision = ep_TP / (ep_TP + ep_FP + 1e-8)
            recall    = ep_TP / (ep_TP + ep_FN + 1e-8)
            fm_val    = float(2 * precision * recall / (precision + recall + 1e-8))

            nr_fn   = ep_FN / (ep_FN + ep_TP + 1e-8)
            nr_fp   = ep_FP / (ep_FP + ep_TN + 1e-8)
            nrm_val = float((nr_fn + nr_fp) / 2.0)

            drd_val = float(ep_drd_num / ep_NU) if ep_NU > 0 else 0.0

            msg += f" | PSNR: {psnr_val:.2f}, SSIM: {ssim_val:.4f}, FM: {fm_val:.4f}, NRM: {nrm_val:.4f}, DRD: {drd_val:.2f}"
                
            if psnr_val > best_psnr:
                best_psnr = psnr_val
                torch.save({"state_dict": model.state_dict(), "dataset": ds_name}, best_ckpt_path)
                msg += " (*Saved Best*)"
            
        print(msg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--lr",         type=float, default=5e-5)
    parser.add_argument("--checkpoint", type=str,   default=CKPT_DEFAULT)
    args = parser.parse_args()

    os.makedirs("logs",       exist_ok=True)
    os.makedirs(CKPT_OUT_DIR, exist_ok=True)

    fieldnames   = ["dataset", "n_train", "n_test",
                    "psnr", "ssim", "fm", "nrm", "drd", "time"]
    write_header = not os.path.exists(LOG_FILE)
    log_fh       = open(LOG_FILE, "a", newline="")
    writer       = csv.DictWriter(log_fh, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    for ds_name in DATASETS:
        ds_root = os.path.join(ARCHIVE_BASE, ds_name)
        print(f"\n{'='*60}\nDataset: {ds_name}")

        n_train = len(BenchmarkDataset(ds_root, "train"))
        n_test  = len(BenchmarkDataset(ds_root, "test"))
        print(f"  train={n_train}  test={n_test}")

        model = cGAN(in_ch=1, out_ch=1).to(device)
        if os.path.exists(args.checkpoint):
            ckpt = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(ckpt["state_dict"])
            print(f"  Loaded checkpoint: {args.checkpoint}")
        else:
            print(f"  WARNING: checkpoint not found at {args.checkpoint}, using random weights.")

        t0 = datetime.now()

        print(f"  Fine-tuning for {args.epochs} epochs …")
        finetune(model, ds_root, ds_name, epochs=args.epochs, lr=args.lr)

        ds_ckpt_dir = os.path.join(CKPT_OUT_DIR, ds_name.replace(" ", "_"))
        os.makedirs(ds_ckpt_dir, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "dataset": ds_name},
                   os.path.join(ds_ckpt_dir, "latest_finetuned.pth"))

        best_ckpt_path = os.path.join(ds_ckpt_dir, "best_finetuned.pth")
        if os.path.exists(best_ckpt_path):
            ckpt = torch.load(best_ckpt_path, map_location=device)
            model.load_state_dict(ckpt["state_dict"])
            print("  Loaded best model for final evaluation.")

        print("  Evaluating …")
        metrics = evaluate(model, ds_root,
                           out_dir=os.path.join("results", "benchmark", ds_name.replace(" ", "_")))
        dt = str(datetime.now() - t0)

        print(f"  PSNR={metrics['psnr']:.2f}  SSIM={metrics['ssim']:.4f}  "
              f"FM={metrics['fm']:.4f}  NRM={metrics['nrm']:.4f}  DRD={metrics['drd']:.2f}")

        writer.writerow({
            "dataset": ds_name,
            "n_train": n_train,
            "n_test":  n_test,
            "psnr":    f"{metrics['psnr']:.4f}",
            "ssim":    f"{metrics['ssim']:.4f}",
            "fm":      f"{metrics['fm']:.4f}",
            "nrm":     f"{metrics['nrm']:.4f}",
            "drd":     f"{metrics['drd']:.4f}",
            "time":    dt,
        })
        log_fh.flush()

        del model
        torch.cuda.empty_cache()

    log_fh.close()
    print(f"\nAll results saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
