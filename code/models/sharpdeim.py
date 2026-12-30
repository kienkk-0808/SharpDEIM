"""
SharpDEIM: Dual-Stream Spatial-Semantic Fusion with DINOv3 for Real-Time Small Object Detection.
Assembles:
  1. DualStreamBackbone (DINOv3 ViT Semantic Stream + Parallel High-Res CNN Spatial Stream)
  2. SpatialTuningAdapter (Windowed Cross-Attention + Gated Fusion -> P2, P3, P4, P5)
  3. HybridEncoder (AIFI + CCFM)
  4. DeformableDecoder (Fast Small-Object Query Selection + CDN + Look-Forward-Twice Refinement)
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from .backbone import DualStreamBackbone
from .sta import SpatialTuningAdapter
from .hybrid_encoder import HybridEncoder
from .decoder import DeformableDecoder


SHARPDEIM_CONFIGS: Dict[str, Dict] = {
    "nano": {
        "vit_model_name": "vit_small_patch16_dinov3.lvd1689m",
        "vit_dim": 192,
        "cnn_channels": (32, 64, 128),
        "cnn_blocks": (1, 1, 1),
        "d_model": 128,
        "num_heads": 4,
        "dim_feedforward": 512,
        "num_rep_blocks": 1,
        "decoder_layers": 3,
        "num_queries": 100,
        "num_dn_queries": 40,
    },
    "small": {
        "vit_model_name": "vit_small_patch16_dinov3.lvd1689m",
        "vit_dim": 384,
        "cnn_channels": (64, 128, 256),
        "cnn_blocks": (2, 2, 2),
        "d_model": 256,
        "num_heads": 8,
        "dim_feedforward": 1024,
        "num_rep_blocks": 2,
        "decoder_layers": 4,
        "num_queries": 300,
        "num_dn_queries": 100,
    },
    "base": {
        "vit_model_name": "vit_base_patch16_dinov3.lvd1689m",
        "vit_dim": 768,
        "cnn_channels": (64, 128, 256),
        "cnn_blocks": (2, 3, 3),
        "d_model": 256,
        "num_heads": 8,
        "dim_feedforward": 1024,
        "num_rep_blocks": 3,
        "decoder_layers": 6,
        "num_queries": 300,
        "num_dn_queries": 100,
    },
}


class SharpDEIM(nn.Module):
    """End-to-end SharpDEIM object detector."""

    def __init__(
        self,
        num_classes: int = 80,
        vit_model_name: str = "vit_small_patch16_dinov3.lvd1689m",
        pretrained_vit: bool = False,
        freeze_vit: bool = True,
        use_timm: bool = True,
        vit_dim: int = 384,
        cnn_channels: Tuple[int, int, int] = (64, 128, 256),
        cnn_blocks: Tuple[int, int, int] = (2, 2, 2),
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        num_rep_blocks: int = 2,
        decoder_layers: int = 4,
        num_queries: int = 300,
        num_dn_queries: int = 100,
    ) -> None:
        super().__init__()
        self.backbone = DualStreamBackbone(
            vit_model_name=vit_model_name,
            pretrained_vit=pretrained_vit,
            freeze_vit=freeze_vit,
            use_timm=use_timm,
            vit_dim=vit_dim,
            cnn_channels=cnn_channels,
            cnn_blocks=cnn_blocks,
        )
        self.sta = SpatialTuningAdapter(
            vit_dim=self.backbone.vit_dim,
            cnn_channels=cnn_channels,
            d_model=d_model,
            num_heads=num_heads,
            window_size=8,
        )
        self.encoder = HybridEncoder(
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            num_rep_blocks=num_rep_blocks,
            aifi_layers=1,
        )
        self.decoder = DeformableDecoder(
            num_classes=num_classes,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=decoder_layers,
            dim_feedforward=dim_feedforward,
            num_queries=num_queries,
            num_levels=4,
            num_points=4,
            num_dn_queries=num_dn_queries,
        )
        self.using_timm = self.backbone.using_timm
        self.vit_model_name = self.backbone.vit_model_name
        self.num_queries = num_queries

    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, object]:
        vit_s16, cnn_feats = self.backbone(images)
        pyramid = self.sta(vit_s16, cnn_feats)
        enc_feats = self.encoder(pyramid)
        return self.decoder(enc_feats, targets=targets)


def build_sharpdeim(
    variant: str = "small",
    num_classes: int = 80,
    pretrained_vit: bool = False,
    freeze_vit: bool = True,
    use_timm: bool = True,
    vit_model_name: Optional[str] = None,
    num_queries: Optional[int] = None,
) -> SharpDEIM:
    """Factory function for SharpDEIM model variants ('nano', 'small', 'base')."""
    if variant not in SHARPDEIM_CONFIGS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(SHARPDEIM_CONFIGS.keys())}.")
    cfg = dict(SHARPDEIM_CONFIGS[variant])
    if vit_model_name is not None:
        cfg["vit_model_name"] = vit_model_name
    if num_queries is not None:
        cfg["num_queries"] = num_queries
    return SharpDEIM(
        num_classes=num_classes,
        pretrained_vit=pretrained_vit,
        freeze_vit=freeze_vit,
        use_timm=use_timm,
        **cfg,
    )
