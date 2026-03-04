import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys
from torchvision.utils import save_image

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
ROOT_DIR = "/home/ramachandra/Downloads/TCS_Docs/DirtyDoc/denoising-shabby-pages"
CHECKPOINT_PATH = "checkpoints/cGAN/latest.pth"
OUTPUT_DIR = "test_results/cGAN"
IMG_SIZE = (256, 256)
BATCH_SIZE = 1
NUM_WORKERS = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    count = 0
    
    loop = tqdm(test_loader, desc="Testing")
    
    with torch.no_grad():
        for idx, (noisy, clean) in enumerate(loop):
            noisy = noisy.to(device)
            clean = clean.to(device)
            
            fake_clean = model.G(noisy)
            
            # Unnormalize [-1, 1] -> [0, 1] for metrics and saving
            fake_clean_01 = torch.clamp((fake_clean + 1) / 2, 0, 1)
            clean_01 = torch.clamp((clean + 1) / 2, 0, 1)
            noisy_01 = torch.clamp((noisy + 1) / 2, 0, 1)
            
            val_psnr = psnr(fake_clean_01, clean_01, data_range=1.0)
            val_ssim = ssim(fake_clean_01, clean_01, data_range=1.0)
            
            total_psnr += val_psnr.item()
            total_ssim += val_ssim.item()
            count += 1
            
            # Save images (first 50)
            if idx < 50:
                # Concatenate noisy, fake_clean, clean horizontally
                comparison = torch.cat([noisy_01, fake_clean_01, clean_01], dim=3)
                save_image(comparison, os.path.join(OUTPUT_DIR, f"test_{idx:04d}.png"))
                
    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    
    print(f"Test Results - PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")
    print(f"Saved sample results to {OUTPUT_DIR}")

if __name__ == "__main__":
    test()
