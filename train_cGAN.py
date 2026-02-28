import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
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
from training_utils import CSVLogger, save_checkpoint, load_checkpoint, ssim_loss, tv_loss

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
IMG_SIZE = (256, 256)
BATCH_SIZE = 2  # Adjust based on VRAM
LEARNING_RATE_G = 2e-4
LEARNING_RATE_D = 5e-5
BETA1 = 0.5
BETA2 = 0.999
EPOCHS = 200
LAMBDA_L1 = 10.0 # Weight for L1 loss in generator
LAMBDA_SSIM = 0.5 # SSIM weight
LAMBDA_TV = 1e-4 # TV weight
NUM_WORKERS = 6

# Test Run config
TEST_RUN = False    # Set to True manually or via logic below
LIMIT_DATA = None   # None for full dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import argparse

def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad=Fasle for all the networks to avoid unnecessary computations"""
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad

def train_one_epoch(model, dataloader, criterion_GAN, criterion_L1, opt_G, opt_D, scaler, epoch, scheduler_G=None, scheduler_D=None, limit_samples=None):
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
            
        # ---------------------
        #  Train Model
        # ---------------------
        noisy = noisy.to(device)
        clean = clean.to(device)
        
        loss_D_item = last_d_loss

        # ---------------------
        #  Train Discriminator
        # ---------------------
        # Update D every step
        set_requires_grad(model.D, True)
        opt_D.zero_grad()
        
        with autocast('cuda'):
            # 1. Real = (Noisy, Clean Identity)
            real_pair = torch.cat((noisy, clean), dim=1)
            
            # 2. Fake = (Noisy, Fake Clean)
            with torch.no_grad():
                fake_clean_D = model.G(noisy)
            fake_pair = torch.cat((noisy, fake_clean_D.detach()), dim=1)
            
            # 3. Mixing
            # Calculate num_patches dynamically based on current batch input size
            B, C, H, W = noisy.shape
            patch_size = model.D.patch_embed.patch_size
            num_patches = (H // patch_size) * (W // patch_size)
            
            # Create coordinate-based mask with random swap rate for balanced training
            mask = torch.zeros((B, num_patches), device=device)
            
            # Select random indices to swap (random between 0% and 100% of patches)
            # This ensures D sees a variety of mixing ratios, including 100% real and 100% fake
            ratio = torch.rand(1).item()
            num_swap = int(num_patches * ratio)
            
            for b in range(noisy.size(0)):
                idx = torch.randperm(num_patches, device=device)[:num_swap]
                mask[b, idx] = 1.0
            
            # Forward D with mixing
            # Output: [B, N, 1] logits
            d_logits = model.D(real_pair, fake_pair, mask)
            
            # Loss (Standard BCE Loss instead of biased Focal Loss)
            # Target is mask directly: 0 for Real, 1 for Fake
            loss_D = nn.functional.binary_cross_entropy_with_logits(
                d_logits.squeeze(-1), 
                mask
            )
            
        scaler.scale(loss_D).backward()
        
        # Gradient Clipping
        scaler.unscale_(opt_D)
        torch.nn.utils.clip_grad_norm_(model.D.parameters(), max_norm=1.0)
        
        scaler.step(opt_D)
        
        loss_D_item = loss_D.item()
        
        # -----------------
        #  Train Generator
        # -----------------
        set_requires_grad(model.D, False)
        opt_G.zero_grad()
        
        with autocast('cuda'):
            # 1. Generate Fake
            fake_clean = model.G(noisy)
            fake_pair_G = torch.cat((noisy, fake_clean), dim=1)
            real_pair = torch.cat((noisy, clean), dim=1)

            # 2. Create Mask (Random mixing for Generator training)
            # We use the same random mixing strategy as the Discriminator
            # to provide more localized, stable gradients.
            mask_G = torch.zeros((noisy.size(0), num_patches), device=device)
            
            ratio_G = torch.rand(1).item()
            num_swap_G = int(num_patches * ratio_G)
            
            for b in range(noisy.size(0)):
                idx = torch.randperm(num_patches, device=device)[:num_swap_G]
                mask_G[b, idx] = 1.0
            
            # 3. Forward D (Mix Real & Fake)
            # D will see a mix of real and fake patches based on mask_G
            d_logits_G = model.D(real_pair, fake_pair_G, mask_G)
            
            # 4. Generator Loss
            # The Generator wants to FOOL the Discriminator.
            # So for the swapped parts (mask=1), G wants D to predict 0 (Real).
            # Target = All Zeros.
            target_G = torch.zeros_like(mask_G)
            
            loss_G_GAN_raw = nn.functional.binary_cross_entropy_with_logits(
                d_logits_G.squeeze(-1), 
                target_G,
                reduction='none'
            )
            # Cast to float32 to prevent float16 overflow when summing over thousands of patches
            loss_G_GAN = loss_G_GAN_raw.to(torch.float32).mean()
            
            # L1, SSIM, TV Losses
            loss_G_L1 = criterion_L1(fake_clean, clean) * LAMBDA_L1
            
            fake_clean_clamped = torch.clamp(fake_clean, -1, 1)
            fake_clean_01 = (fake_clean_clamped + 1) / 2
            clean_01 = (clean + 1) / 2
            
            loss_G_SSIM = ssim_loss(fake_clean_01, clean_01) * LAMBDA_SSIM
            loss_G_TV = tv_loss(fake_clean) * LAMBDA_TV
            
            loss_G = loss_G_GAN + loss_G_L1 + loss_G_SSIM + loss_G_TV 
            
        scaler.scale(loss_G).backward()
        
        # Gradient Clipping
        scaler.unscale_(opt_G)
        torch.nn.utils.clip_grad_norm_(model.G.parameters(), max_norm=1.0)
        
        scaler.step(opt_G)
        
        # Update scaler and step schedulers
        scale_before = scaler.get_scale()
        scaler.update() # Update scaler at end (covers both G and D)
        scale_after = scaler.get_scale()
        
        # Only step schedulers if optimizers actually updated (no NaNs)
        if scale_before <= scale_after:
            if scheduler_D: scheduler_D.step()
            if scheduler_G: scheduler_G.step()
        
        # Logging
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
            noisy = noisy.to(device)
            clean = clean.to(device)
            
            fake_clean = model.G(noisy)
            
            # Unnormalize [-1, 1] -> [0, 1] for metrics
            fake_clean_01 = torch.clamp((fake_clean + 1) / 2, 0, 1)
            clean_01 = torch.clamp((clean + 1) / 2, 0, 1)
            
            val_psnr = psnr(fake_clean_01, clean_01, data_range=1.0)
            val_ssim = ssim(fake_clean_01, clean_01, data_range=1.0)
            
            total_psnr += val_psnr.item()
            total_ssim += val_ssim.item()
            count += 1
            
    return total_psnr / count, total_ssim / count

def main(limit_samples=None):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # 1. Dataset
    ROOT_DIR = "/home/ramachandra/Downloads/TCS_Docs/denoising-shabby-pages"
    
    train_ds = VintageDocumentDataset(root_dir=ROOT_DIR, split="train", image_size=IMG_SIZE)
    val_ds = VintageDocumentDataset(root_dir=ROOT_DIR, split="validate", image_size=IMG_SIZE)
    
    # Check if datasets are empty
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

    # 2. Model
    # Input: Grayscale (1), Output: Grayscale (1)
    model = cGAN(in_ch=1, out_ch=1).to(device)
    
    # 3. Optimizers
    opt_G = optim.Adam(model.G.parameters(), lr=LEARNING_RATE_G, betas=(BETA1, BETA2))
    opt_D = optim.Adam(model.D.parameters(), lr=LEARNING_RATE_D, betas=(BETA1, BETA2))
    
    # Schedulers
    steps_per_epoch = len(train_loader)
    if limit_samples:
        steps_per_epoch = min(steps_per_epoch, limit_samples // BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    scheduler_G = optim.lr_scheduler.OneCycleLR(
        opt_G, max_lr=LEARNING_RATE_G, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos', div_factor=10.0, final_div_factor=10000.0
    )
    scheduler_D = optim.lr_scheduler.OneCycleLR(
        opt_D, max_lr=LEARNING_RATE_D, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos', div_factor=10.0, final_div_factor=10000.0
    )
    
    # 4. Loss
    # We replaced global prediction with per-patch prediction based on mixing.
    # Using standard L1 Loss instead of SmoothL1Loss to prevent blurry outputs
    criterion_L1 = nn.L1Loss()
    
    scaler = GradScaler('cuda')
    
    # 5. Logging
    fieldnames = ['epoch', 'g_loss', 'd_loss', 'val_psnr', 'val_ssim', 'time']
    logger = CSVLogger(LOG_FILE, fieldnames)
    
    # 6. Resume
    latest_ckpt = os.path.join(CHECKPOINT_DIR, 'latest.pth')
    best_ckpt = os.path.join(CHECKPOINT_DIR, 'best.pth')
    
    start_epoch = 1
    best_psnr = 0.0
    
    if os.path.exists(latest_ckpt):
        start_epoch, best_psnr = load_checkpoint(model, None, latest_ckpt, device) # Not loading optimizer for simplicity or bug avoidance, ideally should.
        # To strictly load optimizers:
        checkpoint = torch.load(latest_ckpt, map_location=device)
        opt_G.load_state_dict(checkpoint['optimizer_G'])
        opt_D.load_state_dict(checkpoint['optimizer_D'])
        
        # Only load scheduler state if it matches the current scheduler type
        # OneCycleLR state dict is incompatible with CosineAnnealingLR
        if 'scheduler_G' in checkpoint and checkpoint['scheduler_G'] is not None:
            try:
                scheduler_G.load_state_dict(checkpoint['scheduler_G'])
            except KeyError:
                print("Warning: Could not load scheduler_G state (likely due to changing scheduler type). Starting fresh.")
        if 'scheduler_D' in checkpoint and checkpoint['scheduler_D'] is not None:
            try:
                scheduler_D.load_state_dict(checkpoint['scheduler_D'])
            except KeyError:
                print("Warning: Could not load scheduler_D state (likely due to changing scheduler type). Starting fresh.")
        print("Resumed from latest checkpoint.")
    elif os.path.exists(best_ckpt):
         start_epoch, best_psnr = load_checkpoint(model, None, best_ckpt, device)
         print("Resumed from best checkpoint.")
    
    # 7. Training Loop
    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = datetime.now()
        
        g_loss, d_loss = train_one_epoch(
             model, train_loader, 
             None, criterion_L1, # criterion_GAN is removed, using focal loss directly
             opt_G, opt_D, scaler, 
             epoch,
             scheduler_G, scheduler_D,
             limit_samples=limit_samples
        )
        
        # Validation
        val_psnr, val_ssim = 0.0, 0.0
        if val_loader:
            val_psnr, val_ssim = validate(model, val_loader)
            
        dt = datetime.now() - t0
        
        print(f"Epoch {epoch} | G Loss: {g_loss:.4f} | D Loss: {d_loss:.4f} | PSNR: {val_psnr:.2f} | SSIM: {val_ssim:.4f} | Time: {dt}")
        
        # Log
        logger.log({
            'epoch': epoch,
            'g_loss': f"{g_loss:.4f}",
            'd_loss': f"{d_loss:.4f}",
            'val_psnr': f"{val_psnr:.4f}",
            'val_ssim': f"{val_ssim:.4f}",
            'time': str(dt)
        })
        
        # Checkpoint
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
