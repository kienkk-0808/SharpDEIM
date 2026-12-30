"""
GPU-ready training script for SharpDEIM:
- Contrastive Denoising (CDN) passed automatically during training
- Fixed IoU+NWD-aware VFL/MAL classification loss + NWD-enhanced HungarianMatcher
- Mosaic augmentation with DEIMv2-style No-Aug final epochs
- AMP, Model EMA, Cosine LR with Warmup, gradient clipping
- Built-in Validation Loss + AP@0.5 & Small-Object AP@0.5 (AP50_S) tracking
- Complete checkpoint metadata (model, ema, optimizer, scheduler, using_timm, vit_model_name)
"""

import argparse
import copy
import math
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from datasets import CocoDetectionDataset, SyntheticSmallObjectDataset, collate_fn
from losses import HungarianMatcher, SetCriterion, box_cxcywh_to_xyxy
from losses.criterion import box_iou_matrix
from models import build_sharpdeim


class ModelEMA:
    """Exponential Moving Average of model parameters for improved validation mAP."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 2000.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SharpDEIM for Small Object Detection")
    # Model
    parser.add_argument("--variant", type=str, default="small", choices=["nano", "small", "base"])
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--vit-model", type=str, default=None, help="Override timm DINOv3 model name")
    parser.add_argument("--pretrained-vit", action="store_true", help="Download pretrained DINOv3 ViT via timm")
    parser.add_argument("--unfreeze-vit", action="store_true", help="Fine-tune DINOv3 ViT with 0.1x LR")
    parser.add_argument("--no-timm", action="store_true", help="Use lightweight fallback ViT (offline/CPU test)")

    # Data
    parser.add_argument("--synthetic", action="store_true", help="Use built-in synthetic small-object data")
    parser.add_argument("--train-images", type=str, default="data/train2017")
    parser.add_argument("--train-ann", type=str, default="data/annotations/instances_train2017.json")
    parser.add_argument("--val-images", type=str, default="data/val2017")
    parser.add_argument("--val-ann", type=str, default="data/annotations/instances_val2017.json")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--mosaic-prob", type=float, default=0.5, help="Mosaic augmentation probability")
    parser.add_argument("--no-aug-epochs", type=int, default=10, help="Disable mosaic in final N epochs")

    # Optimization
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--clip-norm", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA Automatic Mixed Precision")
    parser.add_argument("--ema", action="store_true", help="Enable Exponential Moving Average")
    parser.add_argument("--nwd-weight", type=float, default=2.5, help="NWD loss weight for small objects")
    parser.add_argument("--nwd-const", type=float, default=0.05, help="NWD scale constant")

    # Logging & Checkpoints
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after N steps (0 = full epoch)")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    return parser.parse_args()


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    vit_params, main_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "semantic_stream" in name:
            vit_params.append(param)
        else:
            main_params.append(param)
    param_groups = [{"params": main_params, "lr": lr}]
    if vit_params:
        param_groups.append({"params": vit_params, "lr": lr * 0.1})
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)


def _compute_ap(rec: List[float], prec: List[float]) -> float:
    """Standard VOC/COCO 101-point interpolated AP."""
    if not rec:
        return 0.0
    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for thr in [i / 100.0 for i in range(101)]:
        p = 0.0
        for r, pr in zip(mrec, mpre):
            if r >= thr:
                p = max(p, pr)
        ap += p / 101.0
    return ap


@torch.no_grad()
def evaluate(
    model: nn.Module,
    criterion: SetCriterion,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    img_size: int,
    max_steps: int = 0,
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    """Computes validation loss, AP@0.5, and Small-Object AP@0.5 (area < 32^2 px)."""
    model.eval()
    total_loss = 0.0
    steps = 0

    all_preds: List[Tuple[float, int, int, bool]] = []  # (score, cls, img_idx, is_tp)
    small_preds: List[Tuple[float, int, int, bool]] = []
    gt_count_all = 0
    gt_count_small = 0
    small_area_thr = (32.0 / float(img_size)) ** 2  # normalized 32x32 px threshold

    img_counter = 0
    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss, _ = criterion(outputs, targets)

        total_loss += float(loss.item())
        steps += 1

        # Greedy IoU matching for AP@0.5 & AP50_S
        probs = outputs["pred_logits"].sigmoid()
        pred_boxes = outputs["pred_boxes"]

        for b in range(images.shape[0]):
            scores, labels = probs[b].max(dim=-1)
            order = torch.argsort(scores, descending=True)[:100]
            p_scores = scores[order]
            p_labels = labels[order]
            p_xyxy = box_cxcywh_to_xyxy(pred_boxes[b][order])

            gt_boxes = targets[b]["boxes"]
            gt_labels = targets[b]["labels"]
            n_gt = len(gt_labels)
            gt_areas = gt_boxes[:, 2] * gt_boxes[:, 3] if n_gt > 0 else torch.empty(0, device=device)
            gt_is_small = gt_areas < small_area_thr
            gt_count_all += n_gt
            gt_count_small += int(gt_is_small.sum().item()) if n_gt > 0 else 0

            matched_gt = torch.zeros(n_gt, dtype=torch.bool, device=device)
            if n_gt > 0 and len(p_scores) > 0:
                ious, _ = box_iou_matrix(p_xyxy, box_cxcywh_to_xyxy(gt_boxes))
            else:
                ious = None

            for p_i in range(len(p_scores)):
                sc = float(p_scores[p_i].item())
                cl = int(p_labels[p_i].item())
                p_area = float((pred_boxes[b][order[p_i], 2] * pred_boxes[b][order[p_i], 3]).item())
                is_tp = False
                matched_small = False

                if ious is not None:
                    same_cls = (gt_labels == cl) & (~matched_gt)
                    if same_cls.any():
                        cand_ious = torch.where(same_cls, ious[p_i], torch.full_like(ious[p_i], -1.0))
                        best_iou, best_j = cand_ious.max(dim=0)
                        if float(best_iou.item()) >= iou_thr:
                            is_tp = True
                            matched_gt[best_j] = True
                            matched_small = bool(gt_is_small[best_j].item())

                all_preds.append((sc, cl, img_counter, is_tp))
                if (is_tp and matched_small) or ((not is_tp) and p_area < small_area_thr):
                    small_preds.append((sc, cl, img_counter, is_tp))

            img_counter += 1

        if max_steps > 0 and step >= max_steps:
            break

    def _calc_metric(preds: List[Tuple[float, int, int, bool]], total_gt: int) -> float:
        if total_gt == 0 or not preds:
            return 0.0
        preds_sorted = sorted(preds, key=lambda x: x[0], reverse=True)
        tp = 0
        fp = 0
        rec, prec = [], []
        for _, _, _, is_tp in preds_sorted:
            if is_tp:
                tp += 1
            else:
                fp += 1
            rec.append(tp / total_gt)
            prec.append(tp / max(tp + fp, 1))
        return _compute_ap(rec, prec)

    return {
        "val_loss": total_loss / max(steps, 1),
        "ap50": _calc_metric(all_preds, gt_count_all),
        "ap50_s": _calc_metric(small_preds, gt_count_small),
    }


def setup_distributed() -> Tuple[bool, int, int, int]:
    """Initializes DDP when launched with `torchrun`; falls back to single GPU/CPU otherwise."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def main() -> None:
    args = parse_args()
    is_distributed, rank, local_rank, world_size = setup_distributed()
    is_main = (rank == 0)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}" if is_distributed else "cuda")
    else:
        device = torch.device("cpu")

    use_amp = bool(args.amp and device.type == "cuda")
    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
        print(
            f"[SharpDEIM] Device: {device} | DDP: {is_distributed} (world_size={world_size}) | "
            f"Variant: {args.variant} | AMP: {use_amp}"
        )

    # 1. Datasets
    if args.synthetic:
        train_ds = SyntheticSmallObjectDataset(num_samples=32, img_size=args.img_size, seed=42)
        val_ds = SyntheticSmallObjectDataset(num_samples=16, img_size=args.img_size, seed=999)
        num_classes = len(SyntheticSmallObjectDataset.CLASS_NAMES)
        class_names = SyntheticSmallObjectDataset.CLASS_NAMES
    else:
        train_ds = CocoDetectionDataset(
            args.train_images,
            args.train_ann,
            img_size=args.img_size,
            augment=True,
            mosaic_prob=args.mosaic_prob,
        )
        val_ds = CocoDetectionDataset(
            args.val_images,
            args.val_ann,
            img_size=args.img_size,
            augment=False,
            mosaic_prob=0.0,
        )
        num_classes = len(train_ds.class_names) or args.num_classes
        class_names = train_ds.class_names

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        if is_distributed
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    # 2. Model & Criterion
    raw_model = build_sharpdeim(
        variant=args.variant,
        num_classes=num_classes,
        pretrained_vit=args.pretrained_vit,
        freeze_vit=not args.unfreeze_vit,
        use_timm=not args.no_timm,
        vit_model_name=args.vit_model,
        num_queries=args.num_queries,
    ).to(device)

    if is_main:
        total_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
        trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad) / 1e6
        print(
            f"[SharpDEIM] Params: {total_params:.2f}M total | {trainable_params:.2f}M trainable | "
            f"using_timm={raw_model.using_timm} ({raw_model.vit_model_name})"
        )

    if is_distributed:
        model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    else:
        model = raw_model

    matcher = HungarianMatcher(
        cost_class=2.0,
        cost_bbox=5.0,
        cost_giou=2.0,
        cost_nwd=2.0,
        nwd_constant=args.nwd_const,
    )
    weight_dict = {
        "loss_ce": 2.0,
        "loss_bbox": 5.0,
        "loss_giou": 2.0,
        "loss_nwd": args.nwd_weight,
    }
    criterion = SetCriterion(
        num_classes=num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        nwd_constant=args.nwd_const,
    ).to(device)

    optimizer = build_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(args.warmup_epochs, 1))
        progress = (epoch - args.warmup_epochs) / float(max(args.epochs - args.warmup_epochs, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(raw_model) if (args.ema and is_main) else None

    start_epoch = 0
    best_val_loss = float("inf")
    best_ap50 = -1.0

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_ap50 = ckpt.get("best_ap50", -1.0)
        if is_main:
            print(f"[SharpDEIM] Resumed from {args.resume} at epoch {start_epoch}")

    # 3. Training Loop
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # DEIMv2 No-Aug final stage: turn off mosaic in the last `no_aug_epochs`
        if hasattr(train_ds, "mosaic_prob") and args.no_aug_epochs > 0:
            if epoch >= args.epochs - args.no_aug_epochs and train_ds.mosaic_prob > 0.0:
                train_ds.mosaic_prob = 0.0
                if is_main:
                    print(f"[SharpDEIM] Entering No-Aug fine-tuning stage at epoch {epoch + 1} (mosaic=0.0)")

        model.train()
        epoch_loss = 0.0
        steps = 0
        t0 = time.time()

        for step, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                # Pass targets for Contrastive Denoising (CDN) during training
                outputs = model(images, targets=targets)
                loss, loss_logs = criterion(outputs, targets)

            scaler.scale(loss).backward()
            if args.clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(raw_model)

            epoch_loss += float(loss.item())
            steps += 1

            if is_main and (step % args.log_interval == 0 or step == 1):
                dn_str = f", DN: {loss_logs['loss_dn']:.3f}" if "loss_dn" in loss_logs else ""
                print(
                    f"Epoch [{epoch + 1}/{args.epochs}] Step [{step}/{len(train_loader)}] "
                    f"Loss: {loss_logs['loss_total']:.4f} "
                    f"(CE: {loss_logs['loss_ce']:.3f}, L1: {loss_logs['loss_bbox']:.3f}, "
                    f"GIoU: {loss_logs['loss_giou']:.3f}, NWD: {loss_logs['loss_nwd']:.3f}{dn_str})"
                )

            if args.max_steps > 0 and step >= args.max_steps:
                break

        scheduler.step()
        train_loss = epoch_loss / max(steps, 1)

        if is_distributed:
            dist.barrier()

        if is_main:
            eval_model = ema.ema if ema is not None else raw_model
            metrics = evaluate(
                eval_model, criterion, val_loader, device, use_amp, args.img_size, max_steps=args.max_steps
            )
            dt = time.time() - t0
            print(
                f"==> Epoch {epoch + 1} done in {dt:.1f}s | Train Loss: {train_loss:.4f} | "
                f"Val Loss: {metrics['val_loss']:.4f} | AP50: {metrics['ap50']*100:.2f}% | "
                f"AP50_S: {metrics['ap50_s']*100:.2f}%"
            )

            is_best = (metrics["ap50"] > best_ap50) or (
                metrics["ap50"] == best_ap50 and metrics["val_loss"] < best_val_loss
            )
            best_val_loss = min(best_val_loss, metrics["val_loss"])
            best_ap50 = max(best_ap50, metrics["ap50"])

            ckpt_data: Dict[str, object] = {
                "epoch": epoch,
                "variant": args.variant,
                "num_classes": num_classes,
                "class_names": class_names,
                "img_size": args.img_size,
                "num_queries": raw_model.num_queries,
                "using_timm": raw_model.using_timm,
                "vit_model_name": raw_model.vit_model_name,
                "model": raw_model.state_dict(),
                "ema": ema.ema.state_dict() if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_ap50": best_ap50,
            }
            torch.save(ckpt_data, os.path.join(args.output_dir, "sharpdeim_last.pth"))
            if is_best:
                torch.save(ckpt_data, os.path.join(args.output_dir, "sharpdeim_best.pth"))
                print(
                    f"    Saved new best checkpoint (AP50={best_ap50*100:.2f}%, val_loss={best_val_loss:.4f})"
                )

        if is_distributed:
            dist.barrier()

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
