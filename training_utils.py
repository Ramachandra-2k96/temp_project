import torch
import torch.nn.functional as F
import math
import os
import csv
import shutil

def ssim_loss(img1, img2, window_size=11, size_average=True):
    """
    Computes (1 - SSIM) loss.
    img1, img2: [B, C, H, W] in range [-1, 1] or [0, 1]
    """
    # SSIM logic
    if img1.shape[1] > 1:
         # Simplified for grayscale primarily as per user code
         channel = img1.shape[1]
    else:
         channel = 1
    
    # Create window
    def create_window(window_size, channel):
        def _gaussian(window_size, sigma):
            gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
            return gauss/gauss.sum()

        _1D_window = _gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = torch.autograd.Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
        return window

    import math
    window = create_window(window_size, channel).to(img1.device).type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return 1 - ssim_map.mean()
    else:
        return 1 - ssim_map.mean(1).mean(1).mean(1)

def stroke_aware_loss(pred, target):
    """
    Stroke-aware structural loss.
    Detects stroke structure in the GT via a Laplacian filter, then computes
    a weighted L1 where errors inside/near strokes are penalised more heavily.
    pred, target: [B, C, H, W] in range [-1, 1]
    """
    C = target.shape[1]
    lap_k = torch.tensor(
        [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
        dtype=target.dtype, device=target.device
    ).view(1, 1, 3, 3).expand(C, 1, 3, 3).contiguous()

    stroke_map = F.conv2d(target, lap_k, padding=1, groups=C).abs()
    stroke_map = stroke_map / (stroke_map.amax(dim=[2, 3], keepdim=True).clamp(min=1e-4))

    return F.l1_loss(pred * (1.0 + stroke_map), target * (1.0 + stroke_map))

class CSVLogger:
    def __init__(self, filepath, fieldnames):
        self.filepath = filepath
        self.fieldnames = fieldnames
        if not os.path.exists(filepath):
            with open(filepath, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

    def log(self, metrics):
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(metrics)

def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth.tar'):
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    
    # Save copy as latest
    latest_path = os.path.join(checkpoint_dir, 'latest.pth')
    shutil.copyfile(filepath, latest_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best.pth')
        shutil.copyfile(filepath, best_path)

def load_checkpoint(model, optimizer, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        return 0, float('inf') # start_epoch, best_loss (or other metric)
        
    print(f"Loading checkpoint '{checkpoint_path}'")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    start_epoch = checkpoint['epoch'] + 1
    best_metric = checkpoint.get('best_metric', float('inf'))
    print(f"Loaded checkpoint '{checkpoint_path}' (epoch {checkpoint['epoch']})")
    return start_epoch, best_metric
