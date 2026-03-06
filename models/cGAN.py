import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import sys
import os
import math

# Add parent directory to path to import real_edgenext
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from real_edgenext import ConvEncoder, SDTAEncoder, LayerNorm
from vit import Block, PatchEmbed, get_2d_sincos_pos_embed, trunc_normal_

# --- Backbone & U-Net Generator (EdgeNeXt) ---
class EdgeNeXtUNet(nn.Module):
    def __init__(self, backbone_name=None, in_ch=1, out_ch=1):
        super().__init__()
        # Check standard EdgeNeXt models in timm
        candidates = ["edgenext_small", "edgenext_x_small", "edgenext_xx_small", "edgenext_base"]
        
        # Simple selection logic
        name = "edgenext_x_small" # Default
        if backbone_name:
            name = backbone_name
            
        print(f"[cGAN Generator] Using backbone: {name}")

        self.repeat_gray = (in_ch == 1)
        bb_in = 3 if self.repeat_gray else in_ch
        
        # Load backbone
        try:
            self.backbone = timm.create_model(name, features_only=True, in_chans=bb_in, pretrained=True)
        except Exception as e:
            print(f"[WARN] Pretrained failed ({e}), loading random init.")
            self.backbone = timm.create_model(name, features_only=True, in_chans=bb_in, pretrained=False)

        # Get feature channel counts
        # e.g. [48, 96, 192, 384] for small
        feats = self.backbone.feature_info.channels()
        if len(feats) < 4:
            raise RuntimeError("Backbone must provide >= 4 feature maps.")

        # --- Decoder Path (Symmetric/Reversed EdgeNeXt) ---
        
        # Helper to create a storage block: [Reduction] -> [ConvEncoder x N] -> [SDTAEncoder (Optional)]
        def make_decoder_block(in_c, out_c, kernel_size, num_blocks, use_sdta, num_heads, scales):
            layers = []
            
            # 1. Reduction: 2*C -> C (or whatever the concatenated input is)
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=1))
            
            # 2. Replicate the Exact Equivalent Encoder Stages
            for j in range(num_blocks):
                # If use_sdta is true, the last block is an SDTAEncoder according to standard EdgeNeXt
                if use_sdta and j == num_blocks - 1:
                    layers.append(SDTAEncoder(dim=out_c, expan_ratio=4, scales=scales, use_pos_emb=False, num_heads=num_heads))
                else:
                    layers.append(ConvEncoder(dim=out_c, expan_ratio=4, kernel_size=kernel_size))
                
            return nn.Sequential(*layers)

        # Stage 3 bottleneck (Optional mirroring of deepest stage: dim=192, depth=3, k=9, sdta=True, scales=4)
        # Since we want matching parameter counts, we strictly reproduce the depth of the encoder blocks here.
        
        # Bottleneck processing for x4 (feats[-1] which is 192)
        # (Though conventional U-Net processes *after* upsampling, placing one here acts as a true bottleneck matching Stage 3)
        self.dec4 = make_decoder_block(feats[-1], feats[-1], kernel_size=9, num_blocks=3, use_sdta=True, num_heads=4, scales=4)

        # Dec 3: Deepest stage (Matches Encoder Stage 2: K=7, dim=100, depth=6, scales=3)
        self.up3 = nn.ConvTranspose2d(feats[-1], feats[-2], kernel_size=2, stride=2)
        self.dec3 = make_decoder_block(feats[-2]*2, feats[-2], kernel_size=7, num_blocks=6, use_sdta=True, num_heads=4, scales=3)
        
        # Dec 2: Middle stage (Matches Encoder Stage 1: K=5, dim=64, depth=3, scales=2)
        self.up2 = nn.ConvTranspose2d(feats[-2], feats[-3], kernel_size=2, stride=2)
        self.dec2 = make_decoder_block(feats[-3]*2, feats[-3], kernel_size=5, num_blocks=3, use_sdta=True, num_heads=4, scales=2)
        
        # Dec 1: Final feature stage (Matches Encoder Stage 0: K=3, dim=32, depth=3)
        self.up1 = nn.ConvTranspose2d(feats[-3], feats[-4], kernel_size=2, stride=2)
        self.dec1 = make_decoder_block(feats[-4]*2, feats[-4], kernel_size=3, num_blocks=3, use_sdta=False, num_heads=4, scales=2)
        
        # Final Output Projection
        self.up0 = nn.ConvTranspose2d(feats[-4], feats[0], kernel_size=2, stride=2)
        self.dec_up0 = make_decoder_block(feats[0], feats[0], kernel_size=3, num_blocks=3, use_sdta=False, num_heads=4, scales=2)
        self.up_final = nn.ConvTranspose2d(feats[0], feats[0], kernel_size=2, stride=2)
        
        # We need to account for the concatenated original input image (in_ch)
        self.dec0 = nn.Sequential(
            ConvEncoder(dim=feats[0] + in_ch, kernel_size=3),
            nn.Conv2d(feats[0] + in_ch, feats[0]//2, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(feats[0]//2, out_ch, 1)
        )

        # Initialize decoder weights
        decoder_modules = [
            self.dec4,
            self.up3, self.dec3,
            self.up2, self.dec2,
            self.up1, self.dec1,
            self.up0, self.dec_up0, self.up_final, self.dec0
        ]
        for mod in decoder_modules:
            mod.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 1. Encoder
        x_in = x.repeat(1, 3, 1, 1) if self.repeat_gray else x
        features = self.backbone(x_in)
        
        x1, x2, x3, x4 = features[0], features[1], features[2], features[3]

        # 2. Decoder
        # Bottleneck (Match Stage 3)
        d4 = self.dec4(x4)

        # Block 3: 8×8 → 16×16
        d3 = self.up3(d4)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3(d3)

        # Block 2: 16×16 → 32×32
        d2 = self.up2(d3)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)

        # Block 1: 32×32 → 64×64
        d1 = self.up1(d2)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1(d1)

        # Final Up: 64×64 → 128×128 → 256×256
        d0 = self.up0(d1)       # 64×64 → 128×128
        d0 = self.dec_up0(d0)   # Process pure spatial edges
        d0 = self.up_final(d0)  # 128×128 → 256×256

        d0 = torch.cat([d0, x], dim=1)
        return self.dec0(d0)

# --- ViT Discriminator ---

class ViTDiscriminator(nn.Module):
    """
    Vision Transformer based Discriminator.
    Constructed using components from vit.py.
    """
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        in_chans=3,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        **kwargs
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        # MISSING NORMALIZATION FIX: Add LayerNorm after PatchEmbed
        self.patch_norm = norm_layer(embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        # Initialize pos_embed
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        
        # Head for discrimination (1 output logit)
        self.head = nn.Linear(embed_dim, 1)
        
        self.init_std = init_std
        trunc_normal_(self.cls_token, std=self.init_std)
        self.apply(self._init_weights)
        self.fix_init_weight()

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, real_input, fake_input, mask):
        """
        Per-patch discriminator with patch-embedding-space mixing.
        real_input: [B, C, H, W]  cat(noisy, clean)
        fake_input:  [B, C, H, W]  cat(noisy, fake_clean)
        mask:        [B, N]        1 = fake patch token, 0 = real patch token
        Returns:     [B, N, 1]     per-patch logit (1=fake, 0=real)
        """
        B, C, H, W = real_input.shape

        # --- Embed both inputs into patch token space ---
        real_tokens = self.patch_embed(real_input)   # [B, N, D]
        real_tokens = self.patch_norm(real_tokens)

        fake_tokens = self.patch_embed(fake_input)   # [B, N, D]
        fake_tokens = self.patch_norm(fake_tokens)

        _, N, D = real_tokens.shape

        # --- Mix at patch token level ---
        # mask=1 → take fake token, mask=0 → take real token
        m = mask.unsqueeze(-1).expand(B, N, D)       # [B, N, D]
        x = real_tokens * (1.0 - m) + fake_tokens * m  # [B, N, D]

        # --- Positional Embedding ---
        pos_embed = self.pos_embed[:, 1:, :]
        pos_embed = self.interpolate_pos_encoding(pos_embed, N, H, W)

        # --- CLS token ---
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)         # [B, N+1, D]
        cls_pos = self.pos_embed[:, :1, :]
        x = x + torch.cat((cls_pos, pos_embed), dim=1)

        # --- Transformer Blocks ---
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # --- Per-patch prediction (skip CLS token) ---
        x_patches = x[:, 1:, :]    # [B, N, D]
        out = self.head(x_patches) # [B, N, 1]
        return out
    
    def interpolate_pos_encoding(self, pos_embed, target_N, H, W):
        # pos_embed: [1, Source_N, D]
        # target_N: Target number of patches
        # H, W: Input image spatial dimensions to calculate grid
        
        if pos_embed.shape[1] == target_N:
            return pos_embed

        patch_size = self.patch_embed.patch_size
        h_grid = H // patch_size
        w_grid = W // patch_size
        
        dim = pos_embed.shape[-1]
        
        # Calculate source grid size (assuming square init)
        n = int(math.sqrt(pos_embed.shape[1]))
        
        # Reshape to [1, D, n, n]
        pos_embed = pos_embed.reshape(1, n, n, dim).permute(0, 3, 1, 2)
        
        # Interpolate
        pos_embed = F.interpolate(
            pos_embed,
            size=(h_grid, w_grid),
            mode='bicubic',
            align_corners=False,
        )
        
        # Reshape back to [1, Target_N, D]
        pos_embed = pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return pos_embed

# --- Full cGAN Model Wrapper ---

class cGAN(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super().__init__()
        # Generator: Input is Noisy -> Output Clean
        self.G = EdgeNeXtUNet(in_ch=in_ch, out_ch=out_ch)
        
        # Discriminator: Conditional, so sees (Input, Output) concatenation
        # Input channels = in_ch + out_ch
        # Using ViTDiscriminator
        self.D = ViTDiscriminator(in_chans=in_ch + out_ch, embed_dim=128, depth=10, num_heads=4)
    
    def forward(self, x):
        return self.G(x)

if __name__ == "__main__":
    print("Doing dry run for cGAN...")
    model = cGAN(in_ch=1, out_ch=1)
    
    # Dummy inputs
    noisy = torch.randn(1, 1, 256, 256)
    real_img = torch.randn(1, 1, 256, 256)
    fake_img = torch.randn(1, 1, 256, 256)

    # Discriminator takes concatenated (condition, image) pairs
    real_pair = torch.cat([noisy, real_img], dim=1)
    fake_pair = torch.cat([noisy, fake_img], dim=1)

    print(f"Input shape: {real_pair.shape}")
    
    # Test Discriminator: patch-embedding-space mixing
    real_d_input = torch.cat([noisy, real_img], dim=1)   # [1, 2, H, W]
    fake_d_input = torch.cat([noisy, fake_img], dim=1)   # [1, 2, H, W]
    num_patches = model.D.patch_embed.num_patches
    mask = torch.randint(0, 2, (1, num_patches)).float()
    d_out = model.D(real_d_input, fake_d_input, mask)

    print(f"Discriminator Output shape: {d_out.shape}") # Should be [1, 256, 1]
    print("Dry run successful!")

    print("\n" + "="*50)
    print("Model Complexity Analysis")
    print("="*50)

    # 1. Total Generator Parameters
    total_params = sum(p.numel() for p in model.G.parameters())
    trainable_params = sum(p.numel() for p in model.G.parameters() if p.requires_grad)

    # 2. Encoder Parameters (Backbone)
    enc_params = sum(p.numel() for p in model.G.backbone.parameters())

    # 3. Decoder Parameters (Total - Encoder)
    dec_params = total_params - enc_params

    print(f"Encoder Parameters: {enc_params / 1e6:.3f} M")
    print(f"Decoder Parameters: {dec_params / 1e6:.3f} M")
    print(f"Total Generator Params: {total_params / 1e6:.3f} M")

    # 3b. Discriminator Parameters
    d_params = sum(p.numel() for p in model.D.parameters())
    print(f"Total Discriminator Params: {d_params / 1e6:.3f} M")

    # 4. MACs/FLOPs using ptflops if available
    try:
        from ptflops import get_model_complexity_info
        print("\n[ptflops] Calculating MACs for Generator...")
        macs, params = get_model_complexity_info(
            model.G, (1, 256, 256), 
            as_strings=False, 
            print_per_layer_stat=False, 
            verbose=False
        )
        print(f"Generator MACs: {macs / 1e9:.3f} G")
        print(f"Generator FLOPs (approx): {2 * macs / 1e9:.3f} G")
    except ImportError:
        print("\n[WARN] ptflops not installed. Skipping MACs calculation.")
    except Exception as e:
        print(f"\n[WARN] Error calculating MACs: {e}")

