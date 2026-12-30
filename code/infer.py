"""
Inference script for SharpDEIM.
Automatically reconstructs the exact backbone architecture (`using_timm`, `vit_model_name`,
`variant`, `num_queries`) from the checkpoint and prefers EMA weights when available.
"""

import argparse
import os
import time
from typing import List, Tuple

import torch
import torchvision.ops as ops
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw

from datasets.coco_dataset import IMAGENET_MEAN, IMAGENET_STD, SyntheticSmallObjectDataset
from losses import box_cxcywh_to_xyxy
from models import build_sharpdeim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SharpDEIM Inference")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to trained .pth checkpoint")
    parser.add_argument("--variant", type=str, default="small", choices=["nano", "small", "base"])
    parser.add_argument("--num-classes", type=int, default=80)
    parser.add_argument("--num-queries", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--image", type=str, default="", help="Input image path")
    parser.add_argument("--demo", action="store_true", help="Run on a synthetic small-object image")
    parser.add_argument("--output", type=str, default="outputs/pred.png", help="Output visualization path")
    parser.add_argument("--conf-thresh", type=float, default=0.35)
    parser.add_argument("--nms-iou", type=float, default=0.65)
    parser.add_argument("--no-timm", action="store_true", help="Force fallback ViT when running without checkpoint")
    return parser.parse_args()


def make_demo_image(size: int = 320) -> Image.Image:
    """Generates a clean synthetic image containing small objects for inference testing."""
    img = Image.new("RGB", (size, size), (40, 48, 58))
    draw = ImageDraw.Draw(img)
    specs = [
        ("rect", (40, 50, 58, 66), (220, 60, 60)),
        ("rect", (180, 90, 196, 108), (220, 60, 60)),
        ("ellipse", (120, 210, 138, 228), (60, 200, 90)),
        ("ellipse", (250, 150, 266, 166), (60, 200, 90)),
        ("tri", (90, 130, 110, 150), (70, 140, 240)),
    ]
    for kind, (x1, y1, x2, y2), color in specs:
        if kind == "rect":
            draw.rectangle([x1, y1, x2, y2], fill=color, outline=(255, 255, 255))
        elif kind == "ellipse":
            draw.ellipse([x1, y1, x2, y2], fill=color, outline=(255, 255, 255))
        else:
            draw.polygon([((x1 + x2) // 2, y1), (x2, y2), (x1, y2)], fill=color)
    return img


@torch.no_grad()
def postprocess(
    outputs: dict,
    orig_size: Tuple[int, int],
    conf_thresh: float = 0.35,
    nms_iou: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Converts raw decoder logits & normalized cxcywh boxes into filtered xyxy detections."""
    logits = outputs["pred_logits"][0]
    boxes = outputs["pred_boxes"][0]

    probs = logits.sigmoid()
    scores, labels = probs.max(dim=-1)

    keep = scores >= conf_thresh
    scores = scores[keep]
    labels = labels[keep]
    boxes = boxes[keep]

    if boxes.numel() == 0:
        return boxes, scores, labels

    orig_w, orig_h = orig_size
    xyxy = box_cxcywh_to_xyxy(boxes)
    scale = torch.tensor([orig_w, orig_h, orig_w, orig_h], device=xyxy.device, dtype=xyxy.dtype)
    xyxy = (xyxy * scale).clamp(min=0.0)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(max=float(orig_w))
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(max=float(orig_h))

    if nms_iou > 0 and xyxy.shape[0] > 1:
        keep_idx = ops.batched_nms(xyxy, scores, labels, iou_threshold=nms_iou)
        xyxy = xyxy[keep_idx]
        scores = scores[keep_idx]
        labels = labels[keep_idx]

    return xyxy, scores, labels


def draw_detections(
    img: Image.Image,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
) -> Image.Image:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    palette = [(255, 80, 80), (80, 220, 120), (80, 160, 255), (255, 200, 60)]

    for box, score, cls_id in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
        x1, y1, x2, y2 = box
        color = palette[cls_id % len(palette)]
        name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"{name}: {score:.2f}", fill=color)
    return vis


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = SyntheticSmallObjectDataset.CLASS_NAMES
    variant = args.variant
    num_classes = args.num_classes
    img_size = args.img_size
    num_queries = args.num_queries
    use_timm = not args.no_timm
    vit_model_name = None

    ckpt_state = None
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_state = ckpt.get("ema") or ckpt["model"]
        variant = ckpt.get("variant", variant)
        num_classes = ckpt.get("num_classes", num_classes)
        class_names = ckpt.get("class_names", class_names)
        img_size = ckpt.get("img_size", img_size)
        num_queries = ckpt.get("num_queries", num_queries)
        use_timm = ckpt.get("using_timm", use_timm)
        vit_model_name = ckpt.get("vit_model_name", None)
        print(
            f"[SharpDEIM Infer] Loaded checkpoint: {args.checkpoint} "
            f"(variant={variant}, classes={num_classes}, using_timm={use_timm})"
        )
    else:
        print("[SharpDEIM Infer] No checkpoint provided; running with initialized weights.")

    model = build_sharpdeim(
        variant=variant,
        num_classes=num_classes,
        pretrained_vit=False,
        freeze_vit=True,
        use_timm=use_timm,
        vit_model_name=vit_model_name,
        num_queries=num_queries,
    ).to(device)

    if ckpt_state is not None:
        model.load_state_dict(ckpt_state, strict=True)
    model.eval()

    if args.image and os.path.isfile(args.image):
        orig_img = Image.open(args.image).convert("RGB")
    elif args.demo or not args.image:
        orig_img = make_demo_image(size=img_size)
    else:
        raise FileNotFoundError(f"Image not found: {args.image}")

    orig_w, orig_h = orig_img.size
    resized = TF.resize(orig_img, [img_size, img_size])
    tensor = TF.normalize(TF.to_tensor(resized), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(device)

    with torch.no_grad():
        _ = model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

    boxes, scores, labels = postprocess(
        outputs, (orig_w, orig_h), conf_thresh=args.conf_thresh, nms_iou=args.nms_iou
    )
    print(
        f"[SharpDEIM Infer] Device: {device} | Latency: {latency_ms:.1f} ms "
        f"({1000.0 / max(latency_ms, 1e-3):.1f} FPS)"
    )
    print(f"[SharpDEIM Infer] Detections (conf >= {args.conf_thresh}): {len(boxes)}")

    vis = draw_detections(orig_img, boxes, scores, labels, class_names)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    vis.save(args.output)
    print(f"[SharpDEIM Infer] Saved visualization to: {args.output}")


if __name__ == "__main__":
    main()
