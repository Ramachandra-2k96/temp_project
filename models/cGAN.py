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
        
        # We need to account for the concatenated original input image (in_ch)
        self.dec0 = nn.Sequential(
            ConvEncoder(dim=feats[0] + in_ch, kernel_size=3), # Consistent K=3 (small) for high res
            nn.Conv2d(feats[0] + in_ch, feats[0]//2, 3, padding=1), nn.ReLU(True), # Standard tail
            nn.Conv2d(feats[0]//2, out_ch, 1)
        )

        # Initialize decoder weights
        decoder_modules = [
            self.up3, self.dec3,
            self.up2, self.dec2,
            self.up1, self.dec1,
            self.up0, self.dec0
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
        
        # Usually 4 features: stride 4, 8, 16, 32
        x1, x2, x3, x4 = features[0], features[1], features[2], features[3]

        # 2. Decoder
        # Block 3
        d3 = self.up3(x4)
        if d3.shape[-2:] != x3.shape[-2:]:
            d3 = F.interpolate(d3, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3(d3)
        
        # Block 2
        d2 = self.up2(d3)
        if d2.shape[-2:] != x2.shape[-2:]:
            d2 = F.interpolate(d2, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)
        
        # Block 1
        d1 = self.up1(d2)
        if d1.shape[-2:] != x1.shape[-2:]:
            d1 = F.interpolate(d1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1(d1)
        
        # Final Up (from stride 4 to stride 2)
        d0 = self.up0(d1)
        
        # We need to concatenate the original input image features (stride 1) 
        # to give the generator access to the sharp, unscaled original details.
        # This is the missing skip connection!
        if d0.shape[-2:] != x.shape[-2:]:
            d0 = F.interpolate(d0, size=x.shape[-2:], mode="bilinear", align_corners=False)
        
        # Concatenate the original input (x) with the upsampled features (d0)
        # x is [B, in_ch, H, W], d0 is [B, feats[0], H, W]
        d0 = torch.cat([d0, x], dim=1)
        
        # Process to output
        out = self.dec0(d0)
        
        # Upsample to exact input size if needed (just in case of rounding errors)
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
            
        # Direct Reconstruction: Output is the Clean Image
        return out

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

    def forward(self, x, x_fake=None, mask=None):
        """
        x: Real image [B, C, H, W]
        x_fake: Fake image [B, C, H, W] (Optional, if provided, performs mixing)
        mask: Binary mask [B, N] indicating which patches to swap (1=swap/fake, 0=keep/real). 
              If None and x_fake provided, no mixing or handle differently.
        """
        B, C, H, W = x.shape
        
        # Embed Real
        x = self.patch_embed(x) # [B, N, D]
        x = self.patch_norm(x)  # Apply missing normalization
        _, N, D = x.shape

        # Positional Embedding (Handle varying sizes)
        # Interpolate pos_embed to match current N
        pos_embed = self.pos_embed[:, 1:, :] # Remove CLS token part from stored pos_embed
        pos_embed = self.interpolate_pos_encoding(pos_embed, N, H, W)
        
        # If x_fake is provided, we do the mixing strategy
        if x_fake is not None:
            # Embed Fake
            x_f = self.patch_embed(x_fake) # [B, N, D]
            x_f = self.patch_norm(x_f)     # Apply missing normalization
            
            if mask is not None:
                # Expand mask for broadcasting: [B, N] -> [B, N, D]
                # mask is 1 for patches that should be FAKE, 0 for REAL
                m = mask.unsqueeze(-1).expand_as(x)
                
                # Mix: where mask is 1, take fake; where 0, take real
                # Note: user said "swap real and fake image pieces inplace". 
                # If we want a single mixed stream:
                x = x * (1 - m) + x_f * m
            else:
                # If no mask provided but x_fake is, maybe just pass x (standard) or require mask?
                # For now assume mask is always provided if x_fake is.
                pass

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # [B, N+1, D]
        
        # Add Pos Embed (CLS + Interpolated Patches)
        cls_pos = self.pos_embed[:, :1, :] # CLS pos embed
        x = x + torch.cat((cls_pos, pos_embed), dim=1)

        # Transformer Blocks
        for i, blk in enumerate(self.blocks):
            x = blk(x)

        x = self.norm(x)
        
        # Prediction: instead of just CLS token, we want per-patch prediction?
        # User said: "mode sholud preditc which pice of the image is fake and which pice of the image is real."
        # So we need a dense output, not just CLS.
        
        # Remove CLS token for dense prediction
        x_patches = x[:, 1:, :] # [B, N, D]
        
        # Helper head for dense prediction (reuse self.head since it maps D->1)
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
    def __init__(self, in_ch=1, out_ch=1):
        super().__init__()
        # Generator: Input is Noisy -> Output Clean
        self.G = EdgeNeXtUNet(in_ch=in_ch, out_ch=out_ch)
        
        # Discriminator: Conditional, so sees (Input, Output) concatenation
        # Input channels = in_ch + out_ch
        # Using ViTDiscriminator
        self.D = ViTDiscriminator(in_chans=in_ch + out_ch, embed_dim=160, depth=6, num_heads=4)
    
    def forward(self, x):
        return self.G(x)

if __name__ == "__main__":
    print("Doing dry run for cGAN...")
    model = cGAN(in_ch=1, out_ch=1)
    
    # Dummy inputs
    real_img = torch.randn(1, 1, 256, 256) # "Real" (target)
    fake_img = torch.randn(1, 1, 256, 256) # "Fake" (generated)
    
    # cGAN inputs usually: (Condition + Real) or (Condition + Fake)
    # The new discriminator logic mixes "Real Pair" and "Fake Pair" patches?
    # Or just mixes the target/generated part?
    # Assuming we pass the full concatenated tensors to D.
    
    # Let's say we have condition (input noisy)
    noisy = torch.randn(1, 1, 256, 256)
    
    # Real pair
    real_pair = torch.cat([noisy, real_img], dim=1)
    # Fake pair
    fake_pair = torch.cat([noisy, fake_img], dim=1)
    
    # Generate random mask for mixing
    # PatchEmbed num_patches = (256//16)**2 = 256 patches
    num_patches = model.D.patch_embed.num_patches
    mask = torch.randint(0, 2, (1, num_patches)).float()
    
    print(f"Input shape: {real_pair.shape}")
    
    # Test Discriminator with mixing
    # Note: ViTDiscriminator forward now expects (x, x_fake, mask)
    d_out = model.D(real_pair, fake_pair, mask)
    
    print(f"Discriminator Output shape: {d_out.shape}") # Should be [1, num_patches, 1]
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

