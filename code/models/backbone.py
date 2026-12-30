"""
Dual-Stream Backbone for SharpDEIM:
1. Semantic Stream: DINOv3 ViT (Frozen/Pretrained, Patch size 16x16) -> Stride 16 features.
   - Keeps ViT strictly in eval() and under torch.no_grad() when frozen to save GPU VRAM.
   - Cleanly separates `use_timm` (architecture) from `pretrained` (weight download) so
     checkpoints trained with DINOv3 load seamlessly during inference.
2. Spatial Stream: Parallel High-Resolution CNN Branch (Conv 3x3, BN, ReLU) -> Stride 4, 8, 16 features.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + Activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: str = "relu",
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True) if act == "relu" else nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResConvBlock(nn.Module):
    """Lightweight residual 3x3 Conv block preserving fine spatial details."""

    def __init__(self, channels: int, act: str = "relu") -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, kernel_size=3, stride=1, act=act)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True) if act == "relu" else nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class HighResCNNStream(nn.Module):
    """
    Parallel High-Resolution CNN Branch (Spatial Stream).
    Produces multi-scale spatial feature maps at Stride 4, 8, and 16
    to preserve fine-grained boundaries and textures for small objects.
    """

    def __init__(
        self,
        in_channels: int = 3,
        stage_channels: Tuple[int, int, int] = (64, 128, 256),
        blocks_per_stage: Tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        super().__init__()
        c1, c2, c3 = stage_channels

        # Stem: H x W -> H/2 x W/2
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1 // 2, kernel_size=3, stride=2, act="relu"),
            ConvBNAct(c1 // 2, c1 // 2, kernel_size=3, stride=1, act="relu"),
        )

        # Stage 1: H/2 -> H/4 (Stride 4)
        self.stage1 = self._make_stage(c1 // 2, c1, blocks_per_stage[0], stride=2)
        # Stage 2: H/4 -> H/8 (Stride 8)
        self.stage2 = self._make_stage(c1, c2, blocks_per_stage[1], stride=2)
        # Stage 3: H/8 -> H/16 (Stride 16)
        self.stage3 = self._make_stage(c2, c3, blocks_per_stage[2], stride=2)

        self.out_channels = stage_channels

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [ConvBNAct(in_ch, out_ch, kernel_size=3, stride=stride, act="relu")]
        for _ in range(num_blocks):
            layers.append(ResConvBlock(out_ch, act="relu"))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        f4 = self.stage1(x)   # Stride 4
        f8 = self.stage2(f4)  # Stride 8
        f16 = self.stage3(f8) # Stride 16
        return {"s4": f4, "s8": f8, "s16": f16}


class LightweightViTFallback(nn.Module):
    """
    Lightweight ViT (Patch size 16x16) used when `use_timm=False`
    (e.g. offline testing or fast CPU prototyping).
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _build_2d_sincos_pos_embed(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
        y = torch.arange(h, device=device, dtype=torch.float32)
        x = torch.arange(w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        omega = torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)
        omega = 1.0 / (10000.0 ** omega)
        out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
        out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)
        pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
        if pos.shape[1] < dim:
            pos = F.pad(pos, (0, dim - pos.shape[1]))
        return pos.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.patch_embed(x)  # (B, C, H/16, W/16)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, HW, C)
        pos = self._build_2d_sincos_pos_embed(h, w, c, x.device)
        tokens = self.norm(self.blocks(tokens + pos))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class DINOv3SemanticStream(nn.Module):
    """
    Semantic Stream based on DINOv3 ViT (Patch size 16x16).
    - `use_timm=True`: builds the timm DINOv3 architecture (with `pretrained=True/False`).
    - `freeze=True`: freezes weights, keeps ViT in eval() mode, and skips autograd graph.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch16_dinov3.lvd1689m",
        pretrained: bool = False,
        freeze: bool = True,
        use_timm: bool = True,
        fallback_dim: int = 384,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.patch_size = 16
        self.freeze = freeze
        self.using_timm = False

        if use_timm and HAS_TIMM:
            try:
                self.vit = timm.create_model(
                    model_name,
                    pretrained=pretrained,
                    num_classes=0,
                    dynamic_img_size=True,
                )
                self.embed_dim = self.vit.num_features
                self.using_timm = True
            except Exception as exc:
                print(
                    f"[DINOv3SemanticStream] Could not load timm '{model_name}' ({exc}); "
                    "falling back to LightweightViT."
                )
                self.vit = LightweightViTFallback(embed_dim=fallback_dim)
                self.embed_dim = fallback_dim
        else:
            self.vit = LightweightViTFallback(embed_dim=fallback_dim)
            self.embed_dim = fallback_dim

        if self.freeze:
            self.vit.eval()
            for p in self.vit.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.vit.eval()
        return self

    def _forward_vit(self, x: torch.Tensor) -> torch.Tensor:
        if not self.using_timm:
            return self.vit(x)

        b, _, h, w = x.shape
        fh, fw = h // self.patch_size, w // self.patch_size
        feats = self.vit.forward_features(x)
        num_patches = fh * fw
        if feats.ndim == 3:
            spatial_tokens = feats[:, -num_patches:, :]
            return spatial_tokens.transpose(1, 2).reshape(b, self.embed_dim, fh, fw)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                return self._forward_vit(x)
        return self._forward_vit(x)


class DualStreamBackbone(nn.Module):
    """
    Combines DINOv3 ViT Semantic Stream (Stride 16) and Parallel High-Res CNN Stream (Stride 4, 8, 16).
    """

    def __init__(
        self,
        vit_model_name: str = "vit_small_patch16_dinov3.lvd1689m",
        pretrained_vit: bool = False,
        freeze_vit: bool = True,
        use_timm: bool = True,
        vit_dim: int = 384,
        cnn_channels: Tuple[int, int, int] = (64, 128, 256),
        cnn_blocks: Tuple[int, int, int] = (2, 2, 2),
    ) -> None:
        super().__init__()
        self.semantic_stream = DINOv3SemanticStream(
            model_name=vit_model_name,
            pretrained=pretrained_vit,
            freeze=freeze_vit,
            use_timm=use_timm,
            fallback_dim=vit_dim,
        )
        self.spatial_stream = HighResCNNStream(
            in_channels=3,
            stage_channels=cnn_channels,
            blocks_per_stage=cnn_blocks,
        )
        self.vit_dim = self.semantic_stream.embed_dim
        self.cnn_channels = cnn_channels
        self.using_timm = self.semantic_stream.using_timm
        self.vit_model_name = self.semantic_stream.model_name

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        vit_s16 = self.semantic_stream(x)
        cnn_feats = self.spatial_stream(x)
        return vit_s16, cnn_feats
