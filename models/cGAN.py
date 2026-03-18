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


# ---------------------------------------------------------------------------
# Helper: Bilinear upsample + Conv (replaces ConvTranspose2d everywhere)
# Eliminates checkerboard artifacts that arise from overlapping transpose kernels
# ---------------------------------------------------------------------------
def make_upsample(in_c, out_c):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.GELU(),
    )


# --- Backbone & U-Net Generator (EdgeNeXt) ---
class EdgeNeXtUNet(nn.Module):
    def __init__(self, backbone_name=None, in_ch=1, out_ch=1):
        super().__init__()
        candidates = ["edgenext_small", "edgenext_x_small", "edgenext_xx_small", "edgenext_base"]

        name = "edgenext_x_small"  # Default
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

        feats = self.backbone.feature_info.channels()
        # e.g. edgenext_x_small → [32, 64, 100, 192]
        if len(feats) < 4:
            raise RuntimeError("Backbone must provide >= 4 feature maps.")

        # -----------------------------------------------------------------------
        # FIX 1 — Stride-2 Stem Encoder (eliminates blind upsampling)
        # The backbone's earliest skip (x1) lives at stride-4.  We add a dedicated
        # lightweight branch that captures stride-2 features so the two "blind"
        # upsampling steps (stride-4→2 and stride-2→1) both have skip guidance.
        # -----------------------------------------------------------------------
        self.stem_enc = nn.Sequential(
            nn.Conv2d(bb_in, feats[0], kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            ConvEncoder(dim=feats[0], expan_ratio=4, kernel_size=3),
        )

        # -----------------------------------------------------------------------
        # Shared decoder-block factory
        # -----------------------------------------------------------------------
        def make_decoder_block(in_c, out_c, kernel_size, num_blocks, use_sdta, num_heads, scales):
            layers = [nn.Conv2d(in_c, out_c, kernel_size=1)]
            for j in range(num_blocks):
                if use_sdta and j == num_blocks - 1:
                    layers.append(
                        SDTAEncoder(dim=out_c, expan_ratio=4, scales=scales,
                                    use_pos_emb=False, num_heads=num_heads))
                else:
                    layers.append(ConvEncoder(dim=out_c, expan_ratio=4, kernel_size=kernel_size))
            return nn.Sequential(*layers)

        # -----------------------------------------------------------------------
        # FIX 4 — Dec4: proper compress → process → expand bottleneck
        # Previously the 1×1 projection was in_c == out_c (identity-like).
        # Now we compress to half_dim, do all processing there, then expand back.
        # This forces the 1×1 convolutions to actually learn something meaningful
        # and reduces the compute cost of the SDTA blocks simultaneously.
        # -----------------------------------------------------------------------
        half_dim = feats[-1] // 2   # 192 // 2 = 96 for edgenext_x_small
        self.dec4 = nn.Sequential(
            nn.Conv2d(feats[-1], half_dim, kernel_size=1),               # compress (not identity)
            ConvEncoder(dim=half_dim, expan_ratio=4, kernel_size=9),
            ConvEncoder(dim=half_dim, expan_ratio=4, kernel_size=9),
            SDTAEncoder(dim=half_dim, expan_ratio=4, scales=4,
                        use_pos_emb=False, num_heads=4),
            nn.Conv2d(half_dim, feats[-1], kernel_size=1),               # expand back
        )

        # -----------------------------------------------------------------------
        # Decoder path — all ConvTranspose2d replaced with make_upsample
        # (FIX 3: eliminates checkerboard from overlapping transpose kernels)
        # -----------------------------------------------------------------------

        # Stride-32 → Stride-16  (mirrors Encoder Stage 2: k=7, depth=6, SDTA)
        self.up3  = make_upsample(feats[-1], feats[-2])
        self.dec3 = make_decoder_block(feats[-2] * 2, feats[-2],
                                       kernel_size=7, num_blocks=6,
                                       use_sdta=True, num_heads=4, scales=3)

        # Stride-16 → Stride-8   (mirrors Encoder Stage 1: k=5, depth=3, SDTA)
        self.up2  = make_upsample(feats[-2], feats[-3])
        self.dec2 = make_decoder_block(feats[-3] * 2, feats[-3],
                                       kernel_size=5, num_blocks=3,
                                       use_sdta=True, num_heads=4, scales=2)

        # Stride-8 → Stride-4    (mirrors Encoder Stage 0: k=3, depth=3)
        self.up1  = make_upsample(feats[-3], feats[-4])
        self.dec1 = make_decoder_block(feats[-4] * 2, feats[-4],
                                       kernel_size=3, num_blocks=3,
                                       use_sdta=False, num_heads=4, scales=2)

        # Stride-4 → Stride-2
        self.up0     = make_upsample(feats[-4], feats[0])
        self.dec_up0 = make_decoder_block(feats[0], feats[0],
                                          kernel_size=3, num_blocks=2,
                                          use_sdta=False, num_heads=4, scales=2)

        # -----------------------------------------------------------------------
        # FIX 1 (continued) — Stride-2 skip connection block
        # dec_up0 output (feats[0]) is concatenated with stem_enc output (feats[0])
        # giving the network its first high-frequency guidance before full-res.
        # -----------------------------------------------------------------------
        self.dec_half = make_decoder_block(feats[0] * 2, feats[0],
                                           kernel_size=3, num_blocks=2,
                                           use_sdta=False, num_heads=4, scales=2)

        # Stride-2 → Stride-1 (full resolution)
        self.up_final = make_upsample(feats[0], feats[0])

        # -----------------------------------------------------------------------
        # FIX 2 — Full-resolution output head (no more 16-channel squeeze)
        # Previously: feats[0]+in_ch → feats[0]//2 → out_ch  (bottleneck at 16ch)
        # Now:        feats[0]+in_ch → feats[0] → feats[0] → out_ch
        # -----------------------------------------------------------------------
        self.dec0 = nn.Sequential(
            ConvEncoder(dim=feats[0] + in_ch, expan_ratio=4, kernel_size=3),
            nn.Conv2d(feats[0] + in_ch, feats[0], kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feats[0], feats[0], kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(feats[0], out_ch, kernel_size=1),
        )

        # Initialise all decoder weights
        decoder_modules = [
            self.stem_enc,
            self.dec4,
            self.up3,  self.dec3,
            self.up2,  self.dec2,
            self.up1,  self.dec1,
            self.up0,  self.dec_up0,
            self.dec_half,
            self.up_final,
            self.dec0,
        ]
        for mod in decoder_modules:
            mod.apply(self._init_weights)

    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    def forward(self, x):
        # 1. Prepare input
        x_in = x.repeat(1, 3, 1, 1) if self.repeat_gray else x

        # ── FIX 1: extract stride-2 features BEFORE backbone ──────────
        x_half = self.stem_enc(x_in)           # [B, feats[0], H/2, W/2]

        # 2. Backbone encoder
        features = self.backbone(x_in)
        x1, x2, x3, x4 = features[0], features[1], features[2], features[3]

        # 3. Decoder ────────────────────────────────────────────────────

        # Bottleneck (FIX 4: compress → process → expand)
        d4 = self.dec4(x4)

        # Stride-32 → 16
        d3 = self.up3(d4)
        d3 = F.interpolate(d3, size=x3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.dec3(d3)

        # Stride-16 → 8
        d2 = self.up2(d3)
        d2 = F.interpolate(d2, size=x2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.dec2(d2)

        # Stride-8 → 4
        d1 = self.up1(d2)
        d1 = F.interpolate(d1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.dec1(d1)

        # Stride-4 → 2
        d0 = self.up0(d1)
        d0 = self.dec_up0(d0)

        # ── FIX 1: stride-2 skip — first guided upsample ──────────────
        d0 = F.interpolate(d0, size=x_half.shape[2:], mode='bilinear', align_corners=False)
        d0 = torch.cat([d0, x_half], dim=1)    # [B, feats[0]*2, H/2, W/2]
        d0 = self.dec_half(d0)                 # [B, feats[0],   H/2, W/2]

        # Stride-2 → 1 (full resolution)
        d0 = self.up_final(d0)
        d0 = F.interpolate(d0, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Full-res skip with original noisy input
        d0 = torch.cat([d0, x], dim=1)         # [B, feats[0]+in_ch, H, W]

        # FIX 2: full-capacity output head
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

        self.patch_norm = norm_layer(embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1],
                                            int(self.patch_embed.num_patches ** .5),
                                            cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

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
        real_input : [B, C, H, W]  cat(noisy, clean)
        fake_input : [B, C, H, W]  cat(noisy, fake_clean)
        mask       : [B, N]        1 = fake patch token, 0 = real patch token
        Returns    : [B, N, 1]     per-patch logit (1=fake, 0=real)
        """
        B, C, H, W = real_input.shape

        real_tokens = self.patch_embed(real_input)
        real_tokens = self.patch_norm(real_tokens)

        fake_tokens = self.patch_embed(fake_input)
        fake_tokens = self.patch_norm(fake_tokens)

        _, N, D = real_tokens.shape

        m = mask.unsqueeze(-1).expand(B, N, D)
        x = real_tokens * (1.0 - m) + fake_tokens * m

        pos_embed = self.pos_embed[:, 1:, :]
        pos_embed = self.interpolate_pos_encoding(pos_embed, N, H, W)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        cls_pos = self.pos_embed[:, :1, :]
        x = x + torch.cat((cls_pos, pos_embed), dim=1)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        x_patches = x[:, 1:, :]
        return self.head(x_patches)

    def interpolate_pos_encoding(self, pos_embed, target_N, H, W):
        if pos_embed.shape[1] == target_N:
            return pos_embed

        patch_size = self.patch_embed.patch_size
        h_grid = H // patch_size
        w_grid = W // patch_size
        dim = pos_embed.shape[-1]
        n = int(math.sqrt(pos_embed.shape[1]))

        pos_embed = pos_embed.reshape(1, n, n, dim).permute(0, 3, 1, 2)
        pos_embed = F.interpolate(pos_embed, size=(h_grid, w_grid),
                                  mode='bicubic', align_corners=False)
        pos_embed = pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return pos_embed


# --- Full cGAN Model Wrapper ---

class cGAN(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super().__init__()
        self.G = EdgeNeXtUNet(in_ch=in_ch, out_ch=out_ch)
        self.D = ViTDiscriminator(in_chans=in_ch + out_ch,
                                  embed_dim=128, depth=10, num_heads=4,
                                  img_size=256)

    def forward(self, x):
        return self.G(x)


if __name__ == "__main__":
    print("Doing dry run for cGAN...")
    model = cGAN(in_ch=1, out_ch=1)

    noisy   = torch.randn(1, 1, 256, 256)
    real_img = torch.randn(1, 1, 256, 256)
    fake_img = torch.randn(1, 1, 256, 256)

    # Generator forward
    gen_out = model.G(noisy)
    print(f"Generator Output shape: {gen_out.shape}")

    # Discriminator forward
    real_d_input = torch.cat([noisy, real_img], dim=1)
    fake_d_input = torch.cat([noisy, fake_img], dim=1)
    num_patches  = model.D.patch_embed.num_patches
    mask         = torch.randint(0, 2, (1, num_patches)).float()
    d_out        = model.D(real_d_input, fake_d_input, mask)

    print(f"Discriminator Output shape: {d_out.shape}")
    print("Dry run successful!")

    print("\n" + "=" * 50)
    print("Model Complexity Analysis")
    print("=" * 50)

    total_params    = sum(p.numel() for p in model.G.parameters())
    enc_params      = sum(p.numel() for p in model.G.backbone.parameters())
    stem_params     = sum(p.numel() for p in model.G.stem_enc.parameters())
    dec_params      = total_params - enc_params
    d_params        = sum(p.numel() for p in model.D.parameters())

    print(f"Encoder (backbone) Parameters : {enc_params / 1e6:.3f} M")
    print(f"Stem encoder Parameters       : {stem_params / 1e6:.3f} M")
    print(f"Decoder Parameters            : {dec_params / 1e6:.3f} M")
    print(f"Total Generator Params        : {total_params / 1e6:.3f} M")
    print(f"Total Discriminator Params    : {d_params / 1e6:.3f} M")

    try:
        from ptflops import get_model_complexity_info
        print("\n[ptflops] Calculating MACs for Generator...")
        macs, params = get_model_complexity_info(
            model.G, (1, 256, 256),
            as_strings=False, print_per_layer_stat=False, verbose=False)
        print(f"Generator MACs  : {macs / 1e9:.3f} G")
        print(f"Generator FLOPs : {2 * macs / 1e9:.3f} G")
    except ImportError:
        print("\n[WARN] ptflops not installed. Skipping MACs calculation.")
    except Exception as e:
        print(f"\n[WARN] Error calculating MACs: {e}")