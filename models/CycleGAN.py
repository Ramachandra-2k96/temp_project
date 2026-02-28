import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import sys
import os

# Add parent directory to path to import real_edgenext
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from real_edgenext import ConvEncoder, SDTAEncoder, LayerNorm
except ImportError:
    # If running from root
    from real_edgenext import ConvEncoder, SDTAEncoder, LayerNorm

# --- Backbone & U-Net Generator (EdgeNeXt) ---
# Duplicated to ensure standalone file

class EdgeNeXtUNet(nn.Module):
    def __init__(self, backbone_name=None, in_ch=1, out_ch=1):
        super().__init__()
        # Check standard EdgeNeXt models in timm
        candidates = ["edgenext_small", "edgenext_x_small", "edgenext_xx_small", "edgenext_base"]
        
        # Simple selection logic
        name = "edgenext_x_small" # Default
        if backbone_name:
            name = backbone_name
            
        print(f"[CycleGAN Generator] Using backbone: {name}")

        self.repeat_gray = (in_ch == 1)
        bb_in = 3 if self.repeat_gray else in_ch
        
        # Load backbone
        try:
            self.backbone = timm.create_model(name, features_only=True, in_chans=bb_in, pretrained=True)
        except Exception as e:
            print(f"[WARN] Pretrained failed ({e}), loading random init.")
            self.backbone = timm.create_model(name, features_only=True, in_chans=bb_in, pretrained=False)

        # Get feature channel counts
        feats = self.backbone.feature_info.channels()
        if len(feats) < 4:
            raise RuntimeError("Backbone must provide >= 4 feature maps.")

        # --- Decoder Path (Symmetric/Reversed EdgeNeXt) ---
        
        # Helper to create a storage block: [Reduction 1x1] -> [ConvEncoder x N] -> [SDTAEncoder (Optional)]
        def make_decoder_block(in_c, out_c, kernel_size, num_blocks=1, use_sdta=True, num_heads=4, scales=2):
            layers = []
            # 1. Reduction (2*C -> C) because of concatenation
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=1))
            
            # 2. ConvEncoder Blocks (The base block)
            # "n number of conv encoders" - Configurable depth
            for _ in range(num_blocks):
                layers.append(ConvEncoder(dim=out_c, kernel_size=kernel_size))
            
            # 3. SDTAEncoder (1 at the end, if requested)
            if use_sdta:
                # scales must be >= 2 for SDTAEncoder implementation provided
                layers.append(SDTAEncoder(dim=out_c, num_heads=num_heads, scales=scales))
                
            return nn.Sequential(*layers)

        # Dec 3: Deepest stage (Matches Encoder Stage 2: K=7)
        # x4 (deepest) -> up -> matches x3. Resolution is low (e.g. 16x16 or 32x32), kernel is large.
        self.up3 = nn.ConvTranspose2d(feats[-1], feats[-2], kernel_size=2, stride=2)
        # Encoder Stage 2 depth is 9. We use fewer (e.g. 3) to save compute but >1 for "n conv encoders".
        self.dec3 = make_decoder_block(feats[-2]*2, feats[-2], kernel_size=7, num_blocks=3, use_sdta=True, scales=2)
        
        # Dec 2: Middle stage (Matches Encoder Stage 1: K=5)
        # x3 -> up -> matches x2. Resolution increases, kernel decreases.
        self.up2 = nn.ConvTranspose2d(feats[-2], feats[-3], kernel_size=2, stride=2)
        self.dec2 = make_decoder_block(feats[-3]*2, feats[-3], kernel_size=5, num_blocks=3, use_sdta=True, scales=2)
        
        # Dec 1: Final feature stage (Matches Encoder Stage 0: K=3)
        # x2 -> up -> matches x1. Resolution increases, kernel decreases.
        # "no sdta at the end of the final upscale block"
        self.up1 = nn.ConvTranspose2d(feats[-3], feats[-4], kernel_size=2, stride=2)
        self.dec1 = make_decoder_block(feats[-4]*2, feats[-4], kernel_size=3, num_blocks=3, use_sdta=False, scales=2)
        
        # Final Output Projection
        # x1 -> up -> final resolution (almost)
        self.up0 = nn.ConvTranspose2d(feats[-4], feats[0], kernel_size=2, stride=2)
        
        self.dec0 = nn.Sequential(
            ConvEncoder(dim=feats[0], kernel_size=3), # Consistent K=3 (small) for high res
            nn.Conv2d(feats[0], feats[0]//2, 3, padding=1), nn.ReLU(True), # Standard tail
            nn.Conv2d(feats[0]//2, out_ch, 1), 
            nn.Tanh() 
        )

    def forward(self, x):
        # 1. Encoder
        x_in = x.repeat(1, 3, 1, 1) if self.repeat_gray else x
        features = self.backbone(x_in)
        x1, x2, x3, x4 = features[0], features[1], features[2], features[3]

        # 2. Decoder
        d3 = self.up3(x4)
        if d3.shape[-2:] != x3.shape[-2:]:
            d3 = F.interpolate(d3, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        if d2.shape[-2:] != x2.shape[-2:]:
            d2 = F.interpolate(d2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        if d1.shape[-2:] != x1.shape[-2:]:
            d1 = F.interpolate(d1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1(d1)
        
        d0 = self.up0(d1)
        out = self.dec0(d0)
        
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
            
        # Direct Reconstruction: Output is the Clean (or Target Domain) Image
        return out

# --- Discriminator ---
# For CycleGAN, discriminators work on single domain images NOT pairs.

def sn_conv(in_c, out_c, k=4, s=2, p=1, norm=True):
    layers = [torch.nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, k, s, p))]
    if norm:
        layers.append(nn.InstanceNorm2d(out_c, affine=False))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=1, base=32): # Reduced base size to 32
        super().__init__()
        # Simplified architecture to prevent overpowering the generator
        # Keeps Spectral Norm for stability but reduces capacity (channels) 
        self.net = nn.Sequential(
            sn_conv(in_ch, base, norm=False),   # 32
            sn_conv(base, base*2),              # 64
            sn_conv(base*2, base*4),            # 128
            sn_conv(base*4, base*4, s=1),       # 128 (Constant channels at end)
            torch.nn.utils.spectral_norm(nn.Conv2d(base*4, 1, 4, 1, 1))
        )
    def forward(self, x):
        return self.net(x)

# --- Full CycleGAN Model Wrapper ---

class CycleGAN(nn.Module):
    """
    Standard CycleGAN logic:
    G_A2B: Domain A -> Domain B
    G_B2A: Domain B -> Domain A
    D_A: Distinguishes Real A vs Fake A (generated by B->A)
    D_B: Distinguishes Real B vs Fake B (generated by A->B)
    """
    def __init__(self, in_ch=1, out_ch=1):
        super().__init__()
        # Generators
        self.G_A2B = EdgeNeXtUNet(in_ch=in_ch, out_ch=out_ch)
        self.G_B2A = EdgeNeXtUNet(in_ch=out_ch, out_ch=in_ch)
        
        # Discriminators (Unconditional, so in_ch is just image channels)
        # Reduced base to 32 to match generator capacity
        self.D_A = PatchDiscriminator(in_ch=in_ch, base=32)
        self.D_B = PatchDiscriminator(in_ch=out_ch, base=32)
    
    def forward(self, x):
        # We assume X represents Domain A image for default comparison
        # Returns G_A2B(x)
        return self.G_A2B(x)

if __name__ == "__main__":
    print("Doing dry run for CycleGAN...")
    model = CycleGAN(in_ch=1, out_ch=1)
    dummy_A = torch.randn(1, 1, 256, 256)
    dummy_B = torch.randn(1, 1, 256, 256)
    
    # Test Generators
    fake_B = model.G_A2B(dummy_A)
    fake_A = model.G_B2A(dummy_B)
    print(f"Fake B shape: {fake_B.shape}")
    print(f"Fake A shape: {fake_A.shape}")
    
    # Test Cycle
    cycle_A = model.G_B2A(fake_B)
    cycle_B = model.G_A2B(fake_A)
    print(f"Cycle A shape: {cycle_A.shape}")
    
    # Test Discriminators
    d_a_out = model.D_A(fake_A)
    d_b_out = model.D_B(fake_B)
    print(f"Discriminator A output: {d_a_out.shape}")
    print("Dry run successful!")
    
    print("\n" + "="*50)
    print("Model Complexity Analysis (One Generator)")
    print("="*50)

    # 1. Total Generator Parameters (e.g. G_A2B)
    # Both generators are identical architecture
    total_params = sum(p.numel() for p in model.G_A2B.parameters())
    
    # 2. Encoder Parameters (Backbone)
    enc_params = sum(p.numel() for p in model.G_A2B.backbone.parameters())

    # 3. Decoder Parameters
    dec_params = total_params - enc_params

    print(f"Encoder Parameters: {enc_params / 1e6:.3f} M")
    print(f"Decoder Parameters: {dec_params / 1e6:.3f} M")
    print(f"Total Generator Params: {total_params / 1e6:.3f} M")
    print(f"Total CycleGAN Params (2G + 2D): {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M")

    # 3b. Discriminator Parameters
    # CycleGAN has two discriminators (D_A and D_B)
    d_params_a = sum(p.numel() for p in model.D_A.parameters())
    d_params_b = sum(p.numel() for p in model.D_B.parameters())
    print(f"Total Discriminator Params (D_A + D_B): {(d_params_a + d_params_b) / 1e6:.3f} M")

    # 4. MACs/FLOPs using ptflops if available
    try:
        from ptflops import get_model_complexity_info
        print("\n[ptflops] Calculating MACs for ONE Generator...")
        macs, params = get_model_complexity_info(
            model.G_A2B, (1, 256, 256), 
            as_strings=False, 
            print_per_layer_stat=False, 
            verbose=False
        )
        print(f"Single Generator MACs: {macs / 1e9:.3f} G")
        print(f"Single Generator FLOPs (approx): {2 * macs / 1e9:.3f} G")
    except ImportError:
        print("\n[WARN] ptflops not installed. Skipping MACs calculation.")
    except Exception as e:
        print(f"\n[WARN] Error calculating MACs: {e}")
