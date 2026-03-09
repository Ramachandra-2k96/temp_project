import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import os
import sys
import random
from datetime import datetime

# Local imports
from models.cGAN import cGAN
from dataset import VintageDocumentDataset
from training_utils import CSVLogger, save_checkpoint, load_checkpoint, ssim_loss, stroke_aware_loss

# Try importing standard metrics
try:
    from torchmetrics.functional.image import peak_signal_noise_ratio as psnr
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
except ImportError:
    print("torchmetrics not found. Please install it for accurate metrics.")
    sys.exit(1)

# --- Configuration ---
PROJECT_NAME = "cGAN_Document_Denoising"
CHECKPOINT_DIR = "checkpoints/cGAN"
LOG_FILE = "logs/cGAN_training_log.csv"

# Hyperparameters
IMG_SIZE   = (512, 512)  # resize dataset images to this resolution
PATCH_SIZE = 256         # 512/256 = 2x2 = 4 patches per image
BATCH_SIZE = 1
LEARNING_RATE_G = 2e-4
LEARNING_RATE_D = 1e-4 # Made D scale closer to G to avoid mode collapse
BETA1 = 0.5
BETA2 = 0.999
EPOCHS = 200
LAMBDA_L1     = 10.0
LAMBDA_EDGE   = 15.0
LAMBDA_SSIM   = 10.0
LAMBDA_STROKE = 12.0
NUM_WORKERS = 4

# Test Run config
TEST_RUN = False    # Set to True manually or via logic below
LIMIT_DATA = None   # None for full dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import argparse

def _random_crop_patches(noisy: torch.Tensor, clean: torch.Tensor,
                          patch_size: int = PATCH_SIZE,
                          n_patches: int = 4) -> tuple:
    """4 random crop patches per image."""
    B, C, H, W = noisy.shape
    noisy_out, clean_out = [], []
    for b in range(B):
        for _ in range(n_patches):
            y = random.randint(0, H - patch_size)
            x = random.randint(0, W - patch_size)
            noisy_out.append(noisy[b:b+1, :, y:y+patch_size, x:x+patch_size])
            clean_out.append(clean[b:b+1, :, y:y+patch_size, x:x+patch_size])
    return torch.cat(noisy_out, dim=0), torch.cat(clean_out, dim=0)


def _patchify(t: torch.Tensor, patch: int = PATCH_SIZE) -> torch.Tensor:
    """Reshape [B, C, H, W] → [B*(H//patch)*(W//patch), C, patch, patch] with no data copy."""
    B, C, H, W = t.shape
    gh, gw = H // patch, W // patch
    return (
        t.reshape(B, C, gh, patch, gw, patch)
         .permute(0, 2, 4, 1, 3, 5)
         .contiguous()
         .view(B * gh * gw, C, patch, patch)
    )


def _add_global_view(patches: torch.Tensor, original: torch.Tensor, patch: int = PATCH_SIZE) -> torch.Tensor:
    """Append a whole-image global view (downsampled to patch×patch) to the patch batch.

    patches : [B*gh*gw, C, patch, patch]  — the 16 cropped tiles
    original: [B, C, H, W]               — the original full-resolution image
    returns : [B*gh*gw + B, C, patch, patch]  — tiles + 1 global view per image
    """
    global_view = torch.nn.functional.interpolate(
        original, size=(patch, patch), mode='bilinear', align_corners=False
    )
    return torch.cat([patches, global_view], dim=0)


def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad=Fasle for all the networks to avoid unnecessary computations"""
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad

def train_one_epoch(model, dataloader, criterion_GAN, criterion_L1, opt_G, opt_D, scaler_G, scaler_D, epoch, scheduler_G=None, scheduler_D=None, limit_samples=None):
    model.train()
    
    total_batches = len(dataloader)
    if limit_samples is not None:
        total_batches = min(total_batches, limit_samples // dataloader.batch_size)
        
    loop = tqdm(dataloader, desc=f"Epoch {epoch}/{EPOCHS}", total=total_batches, leave=True)
    
    g_loss_total = 0
    d_loss_total = 0
    
    # Keep track of last D loss for reporting when D update is skipped
    last_d_loss = 0.0
    
    for idx, (noisy, clean) in enumerate(loop):
        if limit_samples is not None and idx * dataloader.batch_size >= limit_samples:
            break

        noisy_orig = noisy.to(device)
        clean_orig = clean.to(device)

        noisy, clean = _random_crop_patches(noisy_orig, clean_orig)

        opt_D.zero_grad()

        with autocast('cuda'):
            B, C, H_p, W_p = noisy.shape
            patch_size  = model.D.patch_embed.patch_size
            num_patches = (H_p // patch_size) * (W_p // patch_size)

            with torch.no_grad():
                fake_clean_D = model.G(noisy)

            real_d_input = torch.cat((noisy, clean), dim=1)
            fake_d_input = torch.cat((noisy, fake_clean_D.detach()), dim=1)

            ratio  = 0.3 + torch.rand(1).item() * 0.2
            n_fake = int(num_patches * ratio)
            mask_patch = torch.zeros(B, num_patches, device=device)
            for b in range(B):
                mask_patch[b, torch.randperm(num_patches, device=device)[:n_fake]] = 1.0

            d_logits    = model.D(real_d_input, fake_d_input, mask_patch)
            loss_D = nn.functional.binary_cross_entropy_with_logits(
                d_logits.squeeze(-1), mask_patch
            )

        scaler_D.scale(loss_D).backward()
        scaler_D.unscale_(opt_D)
        torch.nn.utils.clip_grad_norm_(model.D.parameters(), max_norm=1.0)
        scaler_D.step(opt_D)
        scaler_D.update()

        loss_D_item = loss_D.item()

        opt_G.zero_grad()

        with autocast('cuda'):
            fake_clean = model.G(noisy)

            real_d_input  = torch.cat((noisy, clean), dim=1)
            fake_d_input_G = torch.cat((noisy, fake_clean), dim=1)

            mask_G    = torch.ones(B, num_patches, device=device)
            target_G  = torch.zeros(B, num_patches, device=device)
            d_logits_G = model.D(real_d_input, fake_d_input_G, mask_G)
            loss_G_GAN = nn.functional.binary_cross_entropy_with_logits(
                d_logits_G.squeeze(-1), target_G
            )

            loss_G_L1 = criterion_L1(fake_clean, clean) * LAMBDA_L1

            with torch.no_grad():
                dx = torch.abs(clean[:, :, :, 1:] - clean[:, :, :, :-1])
                dy = torch.abs(clean[:, :, 1:, :] - clean[:, :, :-1, :])
                dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
                dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
                edge_map = torch.clamp(dx + dy, 0.0, 1.0)

            loss_G_edges = torch.mean(torch.abs(fake_clean - clean) * edge_map) * LAMBDA_EDGE

            fake_clean_01 = (torch.clamp(fake_clean, -1, 1) + 1) / 2
            clean_01      = (clean + 1) / 2

            loss_G_SSIM   = ssim_loss(fake_clean_01, clean_01) * LAMBDA_SSIM
            loss_G_stroke = stroke_aware_loss(fake_clean, clean) * LAMBDA_STROKE

            loss_G = 1.0 * loss_G_GAN + loss_G_L1 + loss_G_edges + loss_G_SSIM + loss_G_stroke

        scaler_G.scale(loss_G).backward()
        scaler_G.unscale_(opt_G)
        torch.nn.utils.clip_grad_norm_(model.G.parameters(), max_norm=1.0)
        scaler_G.step(opt_G)
        scaler_G.update()

        g_loss_total += loss_G.item()
        d_loss_total += loss_D_item
        loop.set_postfix(G_loss=loss_G.item(), D_loss=loss_D_item)
        
    return g_loss_total / len(dataloader), d_loss_total / len(dataloader)

def validate(model, dataloader):
    model.eval()
    loop = tqdm(dataloader, desc="Validating", leave=False)
    
    total_psnr = 0
    total_ssim = 0
    count = 0
    
    with torch.no_grad():
        for noisy, clean in loop:
            noisy_orig = noisy.to(device)
            clean_orig = clean.to(device)
            _, _, H, _ = noisy_orig.shape

            noisy = _patchify(noisy_orig)
            clean = _patchify(clean_orig)

            fake_clean    = model.G(noisy)
            fake_clean_01 = torch.clamp((fake_clean + 1) / 2, 0, 1)
            clean_01      = torch.clamp((clean      + 1) / 2, 0, 1)

            total_psnr += psnr(fake_clean_01, clean_01, data_range=1.0).item()
            total_ssim += ssim(fake_clean_01, clean_01, data_range=1.0).item()
            count += 1

    return total_psnr / count, total_ssim / count

def main(limit_samples=None):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # 1. Dataset
    ROOT_DIR = "/home/ramachandra/Downloads/TCS_Docs/DirtyDoc/denoising-shabby-pages"
    
    train_ds = VintageDocumentDataset(root_dir=ROOT_DIR, split="train", image_size=IMG_SIZE, color=False)
    val_ds = VintageDocumentDataset(root_dir=ROOT_DIR, split="val", image_size=IMG_SIZE, color=False)
    
    if len(train_ds) == 0:
        print("Error: Train dataset is empty.")
        return
    if len(val_ds) == 0:
        print("Warning: Validation dataset is empty.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True) if len(val_ds) > 0 else None
    
    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
    if limit_samples:
        print(f"Training will stop each epoch after {limit_samples} samples.")

    model = cGAN(in_ch=1, out_ch=1).to(device)

    opt_G = optim.Adam([
        {'params': model.G.backbone.parameters(), 'lr': LEARNING_RATE_G * 0.1},
        {'params': [p for n, p in model.G.named_parameters() if 'backbone' not in n], 'lr': LEARNING_RATE_G}
    ], betas=(BETA1, BETA2))
    opt_D = optim.Adam(model.D.parameters(), lr=LEARNING_RATE_D, betas=(BETA1, BETA2))

    scheduler_G = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt_G, T_0=20, T_mult=2, eta_min=1e-6
    )
    scheduler_D = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt_D, T_0=20, T_mult=2, eta_min=5e-7
    )
    
    criterion_L1 = nn.L1Loss()

    scaler_G = GradScaler('cuda')
    scaler_D = GradScaler('cuda')
    
    fieldnames = ['epoch', 'g_loss', 'd_loss', 'val_psnr', 'val_ssim', 'time']
    logger = CSVLogger(LOG_FILE, fieldnames)

    latest_ckpt = os.path.join(CHECKPOINT_DIR, 'latest.pth')
    best_ckpt = os.path.join(CHECKPOINT_DIR, 'best.pth')
    
    start_epoch = 1
    best_psnr = 0.0
    
    if os.path.exists(latest_ckpt):
        start_epoch, best_psnr = load_checkpoint(model, None, latest_ckpt, device)
        checkpoint = torch.load(latest_ckpt, map_location=device)
        opt_G.load_state_dict(checkpoint['optimizer_G'])
        opt_D.load_state_dict(checkpoint['optimizer_D'])

        if 'scheduler_G' in checkpoint and checkpoint['scheduler_G'] is not None:
            try:
                scheduler_G.load_state_dict(checkpoint['scheduler_G'])
            except Exception as e:
                print(f"Warning: Could not load scheduler_G state ({e}). Starting fresh.")
        if 'scheduler_D' in checkpoint and checkpoint['scheduler_D'] is not None:
            try:
                scheduler_D.load_state_dict(checkpoint['scheduler_D'])
            except Exception as e:
                print(f"Warning: Could not load scheduler_D state ({e}). Starting fresh.")
        print("Resumed from latest checkpoint.")
    elif os.path.exists(best_ckpt):
         start_epoch, best_psnr = load_checkpoint(model, None, best_ckpt, device)
         checkpoint = torch.load(best_ckpt, map_location=device)
         opt_G.load_state_dict(checkpoint['optimizer_G'])
         opt_D.load_state_dict(checkpoint['optimizer_D'])
         if 'scheduler_G' in checkpoint and checkpoint['scheduler_G'] is not None:
             try: scheduler_G.load_state_dict(checkpoint['scheduler_G'])
             except Exception: pass
         if 'scheduler_D' in checkpoint and checkpoint['scheduler_D'] is not None:
             try: scheduler_D.load_state_dict(checkpoint['scheduler_D'])
             except Exception: pass
         print("Resumed from best checkpoint.")
    
    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = datetime.now()

        g_loss, d_loss = train_one_epoch(
             model, train_loader,
             None, criterion_L1,
             opt_G, opt_D, scaler_G, scaler_D,
             epoch,
             None, None,
             limit_samples=limit_samples
        )
        
        if scheduler_G:
            scheduler_G.step()
        if scheduler_D:
            scheduler_D.step()

        val_psnr, val_ssim = 0.0, 0.0
        if val_loader:
            val_psnr, val_ssim = validate(model, val_loader)
            
        dt = datetime.now() - t0
        
        print(f"Epoch {epoch} | G Loss: {g_loss:.4f} | D Loss: {d_loss:.4f} | PSNR: {val_psnr:.2f} | SSIM: {val_ssim:.4f} | Time: {dt}")
        
        logger.log({
            'epoch': epoch,
            'g_loss': f"{g_loss:.4f}",
            'd_loss': f"{d_loss:.4f}",
            'val_psnr': f"{val_psnr:.4f}",
            'val_ssim': f"{val_ssim:.4f}",
            'time': str(dt)
        })

        is_best = val_psnr > best_psnr
        if is_best: 
            best_psnr = val_psnr
            
        save_dict = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer_G': opt_G.state_dict(),
            'optimizer_D': opt_D.state_dict(),
            'scheduler_G': scheduler_G.state_dict() if scheduler_G else None,
            'scheduler_D': scheduler_D.state_dict() if scheduler_D else None,
            'best_metric': best_psnr
        }
        
        save_checkpoint(save_dict, is_best, CHECKPOINT_DIR)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='Limit number of samples per epoch')
    args = parser.parse_args()

    main(limit_samples=args.limit)
