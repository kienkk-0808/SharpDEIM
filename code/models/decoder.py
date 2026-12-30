"""
Small-Object Aware Query Selection, Contrastive Denoising (CDN), & Deformable Transformer Decoder.
Key improvements for accuracy & real-time speed on small objects:
- Prior probability bias initialization (p=0.01) on all classification heads.
- Fast Small-Object Query Selector: learnable per-level feature embeddings + top-K filtering
  BEFORE the 3-layer bbox MLP (drastically cuts P2 FLOPs & VRAM).
- Contrastive Denoising (CDN) training (RT-DETR / DEIMv2 style) for +2..4 AP and fast convergence
  with zero inference overhead.
- Look-Forward-Twice iterative bounding box refinement.
"""

from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=0.0, max=1.0)
    x1 = x.clamp(min=eps)
    x2 = (1.0 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def init_prior_bias(linear: nn.Linear, prior_prob: float = 0.01) -> None:
    bias_val = -math.log((1.0 - prior_prob) / prior_prob)
    nn.init.constant_(linear.bias, bias_val)


class MLP(nn.Module):
    """Simple multi-layer perceptron."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class MSDeformableAttention(nn.Module):
    """
    Pure PyTorch Multi-Scale Deformable Cross-Attention using bilinear grid_sample.
    Works across P2, P3, P4, P5 seamlessly on CPU and CUDA.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_levels: int = 4,
        num_heads: int = 8,
        num_points: int = 4,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.head_dim = d_model // num_heads

        self.sampling_offsets = nn.Linear(d_model, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(d_model, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2
        ).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid_init.reshape(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        memory_list: List[torch.Tensor],
    ) -> torch.Tensor:
        b, n_q, _ = query.shape

        offsets = self.sampling_offsets(query).view(
            b, n_q, self.num_heads, self.num_levels, self.num_points, 2
        )
        attn_weights = self.attention_weights(query).view(
            b, n_q, self.num_heads, self.num_levels * self.num_points
        )
        attn_weights = F.softmax(attn_weights, dim=-1).view(
            b, n_q, self.num_heads, self.num_levels, self.num_points
        )

        ref_xy = reference_points[:, :, :2].view(b, n_q, 1, 1, 1, 2)
        ref_wh = reference_points[:, :, 2:4].view(b, n_q, 1, 1, 1, 2).clamp(min=1e-4)
        sampling_locs = ref_xy + (offsets / self.num_points) * ref_wh * 0.5
        sampling_grids = 2.0 * sampling_locs - 1.0

        output = torch.zeros(
            b, n_q, self.num_heads, self.head_dim, device=query.device, dtype=query.dtype
        )

        for lvl, feat in enumerate(memory_list):
            _, _, h_l, w_l = feat.shape
            val = self.value_proj(feat.flatten(2).transpose(1, 2))
            val = val.view(b, h_l, w_l, self.num_heads, self.head_dim)
            val = val.permute(0, 3, 4, 1, 2).reshape(b * self.num_heads, self.head_dim, h_l, w_l)

            grid_l = sampling_grids[:, :, :, lvl, :, :].permute(0, 2, 1, 3, 4).reshape(
                b * self.num_heads, n_q, self.num_points, 2
            )
            sampled = F.grid_sample(
                val, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False
            )
            sampled = sampled.view(b, self.num_heads, self.head_dim, n_q, self.num_points)
            sampled = sampled.permute(0, 3, 1, 4, 2)

            w_l_attn = attn_weights[:, :, :, lvl, :].unsqueeze(-1)
            output = output + (sampled * w_l_attn).sum(dim=3)

        output = output.reshape(b, n_q, self.d_model)
        return self.output_proj(output)


class DeformableDecoderLayer(nn.Module):
    """Simplified Deformable Transformer Decoder Layer (Self-Attn + MSDeformAttn + FFN)."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        num_levels: int = 4,
        num_points: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn = MSDeformableAttention(
            d_model=d_model, num_levels=num_levels, num_heads=num_heads, num_points=num_points
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        query_pos: torch.Tensor,
        reference_points: torch.Tensor,
        memory_list: List[torch.Tensor],
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = k = tgt + query_pos
        tgt2, _ = self.self_attn(q, k, tgt, attn_mask=self_attn_mask, need_weights=False)
        tgt = self.norm1(tgt + tgt2)

        tgt2 = self.cross_attn(tgt + query_pos, reference_points, memory_list)
        tgt = self.norm2(tgt + tgt2)

        tgt = self.norm3(tgt + self.ffn(tgt))
        return tgt


class SmallObjectQuerySelector(nn.Module):
    """
    Fast Small-Object Aware Query Selector:
    - Adds learnable per-level feature embeddings (differentiable!) to P2..P5 tokens.
    - Scores all tokens with a lightweight Linear head and selects Top-K FIRST,
      then runs the 3-layer bbox MLP ONLY on the Top-K tokens (massive P2 speedup).
    """

    def __init__(
        self,
        d_model: int = 256,
        num_classes: int = 80,
        num_queries: int = 300,
        strides: Tuple[int, ...] = (4, 8, 16, 32),
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.strides = strides
        self.level_embed = nn.Parameter(torch.zeros(len(strides), d_model))
        nn.init.normal_(self.level_embed, std=0.02)

        self.enc_output = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.enc_score_head = nn.Linear(d_model, num_classes)
        init_prior_bias(self.enc_score_head, prior_prob=0.01)

        self.enc_bbox_head = MLP(d_model, d_model, 4, num_layers=3)
        nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0.0)

        # Fixed small-object ranking prior favoring P2/P3 during top-K selection
        self.register_buffer("scale_priority", torch.tensor([0.25, 0.12, 0.0, -0.05]))

    def forward(
        self, feats: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = feats[0].shape[0]
        device = feats[0].device

        tokens_list = []
        anchors_list = []
        priorities = []

        for lvl, feat in enumerate(feats):
            _, _, h, w = feat.shape
            flat = feat.flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1)
            tokens_list.append(flat)

            grid_y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
            grid_x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
            gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")
            base_wh = min(0.05 * (2 ** lvl), 0.8)
            wh = torch.full_like(gx, base_wh)
            anchor = torch.stack([gx, gy, wh, wh], dim=-1).reshape(1, h * w, 4).expand(b, -1, -1)
            anchors_list.append(anchor)
            priorities.append(torch.full((1, h * w), self.scale_priority[lvl].item(), device=device))

        memory = torch.cat(tokens_list, dim=1)    # (B, N_total, C)
        anchors = torch.cat(anchors_list, dim=1)  # (B, N_total, 4)
        prio = torch.cat(priorities, dim=1)       # (1, N_total)

        enc_feat = self.enc_output(memory)
        enc_logits = self.enc_score_head(enc_feat)

        # Select Top-K BEFORE running the 3-layer bbox MLP
        scores = enc_logits.max(dim=-1)[0] + prio
        k = min(self.num_queries, memory.shape[1])
        topk_idx = torch.topk(scores, k, dim=1).indices

        batch_idx = torch.arange(b, device=device).unsqueeze(1)
        topk_feat = enc_feat[batch_idx, topk_idx]
        topk_anchors = anchors[batch_idx, topk_idx]
        topk_logits = enc_logits[batch_idx, topk_idx]

        topk_delta = self.enc_bbox_head(topk_feat)
        topk_boxes = torch.sigmoid(inverse_sigmoid(topk_anchors) + topk_delta)

        init_queries = topk_feat.detach()
        init_ref_boxes = topk_boxes.detach()
        return init_queries, init_ref_boxes, topk_logits, topk_boxes


class ContrastiveDenoisingGenerator(nn.Module):
    """
    Contrastive Denoising (CDN) Query Generator (RT-DETR / DEIMv2 style).
    Creates positive (small box noise) and negative (larger box noise) GT queries
    during training only, accelerating convergence and boosting AP / AP_S with zero
    inference latency overhead.
    """

    def __init__(
        self,
        num_classes: int,
        d_model: int,
        num_dn_queries: int = 100,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 0.4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_dn_queries = num_dn_queries
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        self.label_enc = nn.Embedding(num_classes + 1, d_model)

    def forward(
        self,
        targets: List[Dict[str, torch.Tensor]],
        num_matching_queries: int,
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[Dict]]:
        gt_counts = [len(t["labels"]) for t in targets]
        max_gt = max(gt_counts) if gt_counts else 0
        if max_gt == 0 or self.num_dn_queries <= 0:
            return None, None, None, None

        bs = len(targets)
        num_groups = max(1, self.num_dn_queries // (2 * max_gt))
        pad_size = 2 * max_gt * num_groups

        dn_labels = torch.full((bs, pad_size), self.num_classes, dtype=torch.int64, device=device)
        dn_boxes = torch.zeros((bs, pad_size, 4), dtype=torch.float32, device=device)
        pos_mask = torch.zeros((bs, pad_size), dtype=torch.bool, device=device)
        neg_mask = torch.zeros((bs, pad_size), dtype=torch.bool, device=device)
        gt_indices: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for b_idx, t in enumerate(targets):
            n = len(t["labels"])
            if n == 0:
                gt_indices.append((torch.empty(0, dtype=torch.int64, device=device),
                                   torch.empty(0, dtype=torch.int64, device=device)))
                continue

            labels = t["labels"]
            boxes = t["boxes"]  # (n, 4) cxcywh in [0, 1]

            b_pos_q_idx = []
            b_pos_gt_idx = []

            for g in range(num_groups):
                pos_start = g * 2 * max_gt
                neg_start = pos_start + max_gt

                # Positive group: small noise around GT box
                pos_noise = (torch.rand_like(boxes) * 2.0 - 1.0) * (0.5 * self.box_noise_scale)
                pos_b = boxes.clone()
                pos_b[:, :2] = (pos_b[:, :2] + pos_noise[:, :2] * pos_b[:, 2:]).clamp(0.01, 0.99)
                pos_b[:, 2:] = (pos_b[:, 2:] * (1.0 + pos_noise[:, 2:])).clamp(0.005, 0.99)

                # Negative group: larger noise (shifted away from GT)
                neg_sign = torch.randint(0, 2, boxes.shape, device=device, dtype=torch.float32) * 2.0 - 1.0
                neg_mag = 0.5 * self.box_noise_scale + torch.rand_like(boxes) * self.box_noise_scale
                neg_b = boxes.clone()
                neg_b[:, :2] = (neg_b[:, :2] + neg_sign[:, :2] * neg_mag[:, :2] * neg_b[:, 2:]).clamp(0.01, 0.99)
                neg_b[:, 2:] = (neg_b[:, 2:] * (1.0 + neg_sign[:, 2:] * 0.5 * neg_mag[:, 2:])).clamp(0.005, 0.99)

                # Random label flip noise
                pos_l = labels.clone()
                if self.label_noise_ratio > 0:
                    flip = torch.rand(n, device=device) < (self.label_noise_ratio * 0.5)
                    rand_cls = torch.randint(0, self.num_classes, (n,), device=device)
                    pos_l = torch.where(flip, rand_cls, pos_l)

                dn_labels[b_idx, pos_start : pos_start + n] = pos_l
                dn_boxes[b_idx, pos_start : pos_start + n] = pos_b
                pos_mask[b_idx, pos_start : pos_start + n] = True

                dn_labels[b_idx, neg_start : neg_start + n] = labels
                dn_boxes[b_idx, neg_start : neg_start + n] = neg_b
                neg_mask[b_idx, neg_start : neg_start + n] = True

                b_pos_q_idx.append(torch.arange(pos_start, pos_start + n, device=device))
                b_pos_gt_idx.append(torch.arange(0, n, device=device))

            gt_indices.append((torch.cat(b_pos_q_idx), torch.cat(b_pos_gt_idx)))

        dn_queries = self.label_enc(dn_labels)

        # Build self-attention mask (True = blocked):
        # - Matching queries cannot attend to DN queries
        # - Each DN group can only attend to itself
        total_q = pad_size + num_matching_queries
        attn_mask = torch.zeros((total_q, total_q), dtype=torch.bool, device=device)
        attn_mask[pad_size:, :pad_size] = True
        attn_mask[:pad_size, pad_size:] = True
        for g in range(num_groups):
            s = g * 2 * max_gt
            e = (g + 1) * 2 * max_gt
            attn_mask[s:e, :s] = True
            attn_mask[s:e, e:pad_size] = True

        dn_meta = {
            "pad_size": pad_size,
            "num_groups": num_groups,
            "pos_mask": pos_mask,
            "neg_mask": neg_mask,
            "gt_indices": gt_indices,
        }
        return dn_queries, dn_boxes, attn_mask, dn_meta


class DeformableDecoder(nn.Module):
    """
    Simplified Deformable Transformer Decoder with:
    - Fast Small-Object Query Selection
    - Contrastive Denoising (CDN) during training
    - Look-Forward-Twice iterative bounding box refinement
    """

    def __init__(
        self,
        num_classes: int = 80,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        num_queries: int = 300,
        num_levels: int = 4,
        num_points: int = 4,
        num_dn_queries: int = 100,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.query_selector = SmallObjectQuerySelector(
            d_model=d_model, num_classes=num_classes, num_queries=num_queries
        )
        self.cdn = ContrastiveDenoisingGenerator(
            num_classes=num_classes, d_model=d_model, num_dn_queries=num_dn_queries
        )
        self.query_pos_head = MLP(4, d_model, d_model, num_layers=2)
        self.layers = nn.ModuleList(
            [
                DeformableDecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    num_levels=num_levels,
                    num_points=num_points,
                )
                for _ in range(num_layers)
            ]
        )
        self.class_heads = nn.ModuleList([nn.Linear(d_model, num_classes) for _ in range(num_layers)])
        self.bbox_heads = nn.ModuleList([MLP(d_model, d_model, 4, num_layers=3) for _ in range(num_layers)])

        for ch, bh in zip(self.class_heads, self.bbox_heads):
            init_prior_bias(ch, prior_prob=0.01)
            nn.init.constant_(bh.layers[-1].weight, 0.0)
            nn.init.constant_(bh.layers[-1].bias, 0.0)

    def forward(
        self,
        feats: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, object]:
        tgt, ref_boxes, enc_logits, enc_boxes = self.query_selector(feats)
        num_matching = tgt.shape[1]

        dn_meta = None
        self_attn_mask = None
        if self.training and targets is not None:
            dn_q, dn_b, attn_mask, dn_meta = self.cdn(targets, num_matching, tgt.device)
            if dn_q is not None and dn_b is not None:
                tgt = torch.cat([dn_q, tgt], dim=1)
                ref_boxes = torch.cat([dn_b, ref_boxes], dim=1)
                self_attn_mask = attn_mask

        matching_outputs = []
        dn_outputs = []

        # Look-Forward-Twice: keep un-detached reference boxes for refinement gradients
        ref_boxes_un_detach = ref_boxes

        for idx, layer in enumerate(self.layers):
            ref_in = ref_boxes.detach()
            query_pos = self.query_pos_head(ref_in)
            tgt = layer(tgt, query_pos, ref_in, feats, self_attn_mask=self_attn_mask)

            logits = self.class_heads[idx](tgt)
            delta = self.bbox_heads[idx](tgt)
            pred_boxes = torch.sigmoid(inverse_sigmoid(ref_boxes_un_detach) + delta)

            if dn_meta is not None:
                pad = dn_meta["pad_size"]
                dn_outputs.append({"pred_logits": logits[:, :pad], "pred_boxes": pred_boxes[:, :pad]})
                matching_outputs.append({"pred_logits": logits[:, pad:], "pred_boxes": pred_boxes[:, pad:]})
            else:
                matching_outputs.append({"pred_logits": logits, "pred_boxes": pred_boxes})

            ref_boxes_un_detach = pred_boxes
            ref_boxes = pred_boxes.detach()

        out: Dict[str, object] = {
            "pred_logits": matching_outputs[-1]["pred_logits"],
            "pred_boxes": matching_outputs[-1]["pred_boxes"],
            "aux_outputs": matching_outputs[:-1],
            "enc_outputs": {"pred_logits": enc_logits, "pred_boxes": enc_boxes},
        }
        if dn_meta is not None:
            out["dn_outputs"] = dn_outputs
            out["dn_meta"] = dn_meta
        return out
