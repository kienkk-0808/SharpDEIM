"""
DEIMv2-Enhanced Losses & Hungarian Matcher for SharpDEIM (Small-Object Prioritized):
- Fixed IoU+NWD-Aware Varifocal / MAL Classification Loss:
    Uses explicit boolean `pos_mask` (never treats IoU=0 small objects as negatives!)
    and blends IoU + NWD quality targets so tiny objects receive strong positive gradients from epoch 1.
- NWD-Enhanced HungarianMatcher (Focal + L1 + GIoU + NWD cost).
- Contrastive Denoising (CDN) auxiliary loss support.
- L1 + GIoU + Normalized Wasserstein Distance (NWD) box losses.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_xyxy_to_cxcywh(x: torch.Tensor) -> torch.Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    return torch.stack([(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0], dim=-1)


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    iou = inter / union
    return iou, union


def generalized_box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    iou, union = box_iou_matrix(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    area_c = wh[:, :, 0] * wh[:, :, 1] + 1e-6
    return iou - (area_c - union) / area_c


def normalized_wasserstein_distance(
    pred_cxcywh: torch.Tensor, target_cxcywh: torch.Tensor, constant: float = 0.05
) -> torch.Tensor:
    """
    Normalized Wasserstein Distance (NWD) between paired boxes in normalized [0, 1] cxcywh format.
    Models each box as a 2D Gaussian N([cx, cy], diag((w/2)^2, (h/2)^2)).
    Returns NWD similarity in (0, 1]; loss is 1 - NWD.
    """
    cx1, cy1, w1, h1 = pred_cxcywh.unbind(-1)
    cx2, cy2, w2, h2 = target_cxcywh.unbind(-1)
    w2_dist = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 + 0.25 * ((w1 - w2) ** 2 + (h1 - h2) ** 2)
    return torch.exp(-torch.sqrt(w2_dist + 1e-8) / constant)


def normalized_wasserstein_distance_matrix(
    boxes1_cxcywh: torch.Tensor, boxes2_cxcywh: torch.Tensor, constant: float = 0.05
) -> torch.Tensor:
    """Pairwise NWD similarity matrix (N, M) for Hungarian matching."""
    diff_xy = boxes1_cxcywh[:, None, :2] - boxes2_cxcywh[None, :, :2]
    diff_wh = boxes1_cxcywh[:, None, 2:] - boxes2_cxcywh[None, :, 2:]
    w2_dist = (diff_xy ** 2).sum(dim=-1) + 0.25 * (diff_wh ** 2).sum(dim=-1)
    return torch.exp(-torch.sqrt(w2_dist + 1e-8) / constant)


def _greedy_linear_assignment(cost_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch fallback if scipy is not installed."""
    n_q, n_t = cost_matrix.shape
    if n_q == 0 or n_t == 0:
        empty = torch.empty(0, dtype=torch.int64)
        return empty, empty
    matched_q, matched_t = [], []
    used_q = set()
    used_t = set()
    flat_idx = torch.argsort(cost_matrix.reshape(-1))
    for idx in flat_idx.tolist():
        q = idx // n_t
        t = idx % n_t
        if q not in used_q and t not in used_t:
            used_q.add(q)
            used_t.add(t)
            matched_q.append(q)
            matched_t.append(t)
            if len(matched_t) == min(n_q, n_t):
                break
    return torch.tensor(matched_q, dtype=torch.int64), torch.tensor(matched_t, dtype=torch.int64)


class HungarianMatcher(nn.Module):
    """Bipartite matching with Focal + L1 + GIoU + NWD costs for small object stability."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_nwd: float = 2.0,
        nwd_constant: float = 0.05,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_nwd = cost_nwd
        self.nwd_constant = nwd_constant
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def forward(
        self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        bs, num_queries = outputs["pred_logits"].shape[:2]
        out_prob = outputs["pred_logits"].float().flatten(0, 1).sigmoid()
        out_bbox = outputs["pred_boxes"].float().flatten(0, 1)

        tgt_ids = torch.cat([t["labels"] for t in targets])
        tgt_bbox = torch.cat([t["boxes"].float() for t in targets])

        if tgt_ids.numel() == 0:
            return [
                (torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))
                for _ in targets
            ]

        neg_cost = (1 - self.focal_alpha) * (out_prob ** self.focal_gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost = self.focal_alpha * ((1 - out_prob) ** self.focal_gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost[:, tgt_ids] - neg_cost[:, tgt_ids]

        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -generalized_box_iou_matrix(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        cost_nwd = -normalized_wasserstein_distance_matrix(out_bbox, tgt_bbox, constant=self.nwd_constant)

        c = (
            self.cost_bbox * cost_bbox
            + self.cost_class * cost_class
            + self.cost_giou * cost_giou
            + self.cost_nwd * cost_nwd
        )
        c = c.view(bs, num_queries, -1).cpu()

        sizes = [len(t["boxes"]) for t in targets]
        indices = []
        offset = 0
        for i, sz in enumerate(sizes):
            if sz == 0:
                indices.append((torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)))
                continue
            c_i = c[i, :, offset : offset + sz]
            offset += sz
            if HAS_SCIPY:
                row_ind, col_ind = linear_sum_assignment(c_i.numpy())
                indices.append(
                    (torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64))
                )
            else:
                indices.append(_greedy_linear_assignment(c_i))
        return indices


class SetCriterion(nn.Module):
    """
    SharpDEIM Loss Criterion:
      - Fixed IoU+NWD-aware Varifocal / MAL Classification Loss (never penalizes IoU=0 positives!)
      - L1 BBox Loss
      - GIoU BBox Loss
      - NWD (Normalized Wasserstein Distance) Loss for Small Object Detection
      - Contrastive Denoising (CDN) auxiliary losses
    """

    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float] | None = None,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        nwd_constant: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.nwd_constant = nwd_constant
        self.weight_dict = weight_dict or {
            "loss_ce": 2.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_nwd": 2.5,
        }

    @staticmethod
    def _get_src_permutation_idx(
        indices: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_labels(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        num_boxes: float,
    ) -> Dict[str, torch.Tensor]:
        src_logits = outputs["pred_logits"].float()
        idx = self._get_src_permutation_idx(indices)

        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_scores = torch.zeros_like(src_logits)
        pos_mask = torch.zeros_like(src_logits, dtype=torch.bool)

        if idx[0].numel() > 0:
            src_boxes = outputs["pred_boxes"][idx].float()
            tgt_boxes = torch.cat([t["boxes"][J].float() for t, (_, J) in zip(targets, indices)])
            iou, _ = box_iou_matrix(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes))
            iou_diag = torch.diag(iou).detach().clamp(min=0.0, max=1.0)
            nwd_diag = normalized_wasserstein_distance(
                src_boxes, tgt_boxes, constant=self.nwd_constant
            ).detach().clamp(min=0.0, max=1.0)

            # Blend IoU & NWD quality so tiny objects with IoU=0 still get positive supervision
            quality = (0.5 * iou_diag + 0.5 * nwd_diag).clamp(min=0.05, max=1.0).to(target_scores.dtype)
            target_scores[idx[0], idx[1], target_classes_o] = quality
            pos_mask[idx[0], idx[1], target_classes_o] = True

        prob = src_logits.sigmoid()
        # Explicit pos/neg VFL weighting (positives NEVER fall into negative branch)
        neg_weight = self.focal_alpha * prob.pow(self.focal_gamma)
        weight = torch.where(pos_mask, target_scores, neg_weight)

        loss_bce = F.binary_cross_entropy_with_logits(src_logits, target_scores, reduction="none")
        loss_ce = (loss_bce * weight).sum() / max(num_boxes, 1.0)
        return {"loss_ce": loss_ce}

    def loss_boxes(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        num_boxes: float,
    ) -> Dict[str, torch.Tensor]:
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            zero = outputs["pred_boxes"].sum() * 0.0
            return {"loss_bbox": zero, "loss_giou": zero, "loss_nwd": zero}

        src_boxes = outputs["pred_boxes"][idx].float()
        target_boxes = torch.cat([t["boxes"][J].float() for t, (_, J) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none").sum() / max(num_boxes, 1.0)

        giou = torch.diag(
            generalized_box_iou_matrix(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        )
        loss_giou = (1.0 - giou).sum() / max(num_boxes, 1.0)

        nwd = normalized_wasserstein_distance(src_boxes, target_boxes, constant=self.nwd_constant)
        loss_nwd = (1.0 - nwd).sum() / max(num_boxes, 1.0)

        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou, "loss_nwd": loss_nwd}

    def _compute_stage_losses(
        self,
        stage_out: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        num_boxes: float,
        indices: List[Tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> Dict[str, torch.Tensor]:
        if indices is None:
            indices = self.matcher(stage_out, targets)
        losses = {}
        losses.update(self.loss_labels(stage_out, targets, indices, num_boxes))
        losses.update(self.loss_boxes(stage_out, targets, indices, num_boxes))
        return losses

    def forward(
        self, outputs: Dict[str, object], targets: List[Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        num_boxes = max(float(sum(len(t["labels"]) for t in targets)), 1.0)
        total_loss = torch.zeros((), device=outputs["pred_logits"].device)
        log_dict: Dict[str, float] = {}

        # 1. Main decoder output
        main_losses = self._compute_stage_losses(outputs, targets, num_boxes)
        for k, v in main_losses.items():
            total_loss = total_loss + self.weight_dict.get(k, 1.0) * v
            log_dict[k] = float(v.detach().item())

        # 2. Auxiliary decoder layers
        for i, aux_out in enumerate(outputs.get("aux_outputs", [])):
            aux_losses = self._compute_stage_losses(aux_out, targets, num_boxes)
            for k, v in aux_losses.items():
                total_loss = total_loss + self.weight_dict.get(k, 1.0) * v
                log_dict[f"{k}_aux{i}"] = float(v.detach().item())

        # 3. Encoder query-selection output
        if "enc_outputs" in outputs:
            enc_losses = self._compute_stage_losses(outputs["enc_outputs"], targets, num_boxes)
            for k, v in enc_losses.items():
                total_loss = total_loss + self.weight_dict.get(k, 1.0) * v
                log_dict[f"{k}_enc"] = float(v.detach().item())

        # 4. Contrastive Denoising (CDN) losses
        if "dn_outputs" in outputs and "dn_meta" in outputs:
            dn_meta = outputs["dn_meta"]
            dn_num_boxes = max(num_boxes * dn_meta["num_groups"], 1.0)
            dn_indices = dn_meta["gt_indices"]
            dn_total = 0.0
            for i, dn_out in enumerate(outputs["dn_outputs"]):
                dn_losses = self._compute_stage_losses(dn_out, targets, dn_num_boxes, indices=dn_indices)
                for k, v in dn_losses.items():
                    w = self.weight_dict.get(k, 1.0)
                    total_loss = total_loss + w * v
                    dn_total += float((w * v).detach().item())
            log_dict["loss_dn"] = dn_total

        log_dict["loss_total"] = float(total_loss.detach().item())
        return total_loss, log_dict
