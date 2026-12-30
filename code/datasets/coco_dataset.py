"""
Dataset loaders for SharpDEIM:
1. CocoDetectionDataset: Standard COCO-format JSON dataset (COCO, VisDrone-COCO, AI-TOD, SODA-D)
   with Mosaic augmentation (proven small-object booster, toggleable for DEIMv2 no-aug final epochs).
2. SyntheticSmallObjectDataset: Built-in synthetic small-object dataset for instant smoke testing.
Boxes are returned in normalized [cx, cy, w, h] format in [0, 1].
"""

import json
import os
import random
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CocoDetectionDataset(Dataset):
    """
    COCO-format dataset loader for object detection with Mosaic + Color/Flip augmentation.
    """

    def __init__(
        self,
        img_dir: str,
        ann_file: str,
        img_size: int = 640,
        augment: bool = True,
        mosaic_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.img_dir = img_dir
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = mosaic_prob if augment else 0.0

        with open(ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
        self.cat_id_to_label = {c["id"]: i for i, c in enumerate(categories)}
        self.class_names = [c["name"] for c in categories]

        self.images = coco["images"]
        self.img_to_anns: Dict[int, List[dict]] = {img["id"]: [] for img in self.images}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            if ann["image_id"] in self.img_to_anns and ann["category_id"] in self.cat_id_to_label:
                self.img_to_anns[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def _load_single(self, idx: int) -> Tuple[Image.Image, List[List[float]], List[int], int]:
        info = self.images[idx]
        path = os.path.join(self.img_dir, info["file_name"])
        img = Image.open(path).convert("RGB")
        orig_w, orig_h = img.size

        boxes_xyxy = []
        labels = []
        for ann in self.img_to_anns[info["id"]]:
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            x1 = max(0.0, x) / orig_w
            y1 = max(0.0, y) / orig_h
            x2 = min(float(orig_w), x + w) / orig_w
            y2 = min(float(orig_h), y + h) / orig_h
            if (x2 - x1) > 1e-4 and (y2 - y1) > 1e-4:
                boxes_xyxy.append([x1, y1, x2, y2])
                labels.append(self.cat_id_to_label[ann["category_id"]])

        return img, boxes_xyxy, labels, info["id"]

    def _load_mosaic(self, idx: int) -> Tuple[Image.Image, List[List[float]], List[int], int]:
        s = self.img_size
        cx = random.randint(int(s * 0.3), int(s * 0.7))
        cy = random.randint(int(s * 0.3), int(s * 0.7))
        canvas = Image.new("RGB", (s, s), (114, 114, 114))

        indices = [idx] + [random.randint(0, len(self.images) - 1) for _ in range(3)]
        quadrants = [
            (0, 0, cx, cy),       # top-left
            (cx, 0, s, cy),       # top-right
            (0, cy, cx, s),       # bottom-left
            (cx, cy, s, s),       # bottom-right
        ]

        all_boxes: List[List[float]] = []
        all_labels: List[int] = []
        main_img_id = self.images[idx]["id"]

        for q_idx, (qx1, qy1, qx2, qy2) in zip(indices, quadrants):
            qw, qh = qx2 - qx1, qy2 - qy1
            if qw <= 1 or qh <= 1:
                continue
            img, boxes, labels, _ = self._load_single(q_idx)
            img_r = TF.resize(img, [qh, qw])
            canvas.paste(img_r, (qx1, qy1))

            for (x1, y1, x2, y2), lbl in zip(boxes, labels):
                nx1 = (qx1 + x1 * qw) / s
                ny1 = (qy1 + y1 * qh) / s
                nx2 = (qx1 + x2 * qw) / s
                ny2 = (qy1 + y2 * qh) / s
                if (nx2 - nx1) > 2.0 / s and (ny2 - ny1) > 2.0 / s:
                    all_boxes.append([nx1, ny1, nx2, ny2])
                    all_labels.append(lbl)

        return canvas, all_boxes, all_labels, main_img_id

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.augment and self.mosaic_prob > 0.0 and len(self.images) >= 4 and random.random() < self.mosaic_prob:
            img, boxes_xyxy, labels, img_id = self._load_mosaic(idx)
            orig_w, orig_h = self.img_size, self.img_size
        else:
            img, boxes_xyxy, labels, img_id = self._load_single(idx)
            orig_w, orig_h = img.size
            img = TF.resize(img, [self.img_size, self.img_size])

        if len(boxes_xyxy) == 0:
            boxes_cxcywh = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        else:
            xyxy = torch.tensor(boxes_xyxy, dtype=torch.float32).clamp(0.0, 1.0)
            cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
            cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
            w = (xyxy[:, 2] - xyxy[:, 0]).clamp(min=1e-4)
            h = (xyxy[:, 3] - xyxy[:, 1]).clamp(min=1e-4)
            boxes_cxcywh = torch.stack([cx, cy, w, h], dim=-1)
            labels_t = torch.tensor(labels, dtype=torch.int64)

        if self.augment:
            if random.random() < 0.5:
                img = TF.hflip(img)
                if boxes_cxcywh.numel() > 0:
                    boxes_cxcywh[:, 0] = 1.0 - boxes_cxcywh[:, 0]
            if random.random() < 0.3:
                img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
                img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))

        img_t = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        target = {
            "boxes": boxes_cxcywh,
            "labels": labels_t,
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
        }
        return img_t, target


class SyntheticSmallObjectDataset(Dataset):
    """
    Synthetic small-object dataset for fast pipeline verification & smoke tests.
    Generates RGB images with small colored shapes (8px - 28px) and exact ground-truth boxes.
    """

    CLASS_NAMES = ["small_car", "pedestrian", "drone"]
    COLORS = [(220, 60, 60), (60, 200, 90), (70, 140, 240)]

    def __init__(self, num_samples: int = 64, img_size: int = 320, seed: int = 42) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.img_size = img_size
        self.seed = seed
        self.mosaic_prob = 0.0

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rng = random.Random(self.seed + idx)
        bg = (rng.randint(25, 60), rng.randint(30, 70), rng.randint(35, 75))
        img = Image.new("RGB", (self.img_size, self.img_size), bg)
        draw = ImageDraw.Draw(img)

        num_objs = rng.randint(3, 8)
        boxes = []
        labels = []
        for _ in range(num_objs):
            cls_id = rng.randint(0, len(self.CLASS_NAMES) - 1)
            w = rng.randint(8, 28)
            h = rng.randint(8, 28)
            x1 = rng.randint(4, self.img_size - w - 4)
            y1 = rng.randint(4, self.img_size - h - 4)
            x2 = x1 + w
            y2 = y1 + h

            color = self.COLORS[cls_id]
            if cls_id == 0:
                draw.rectangle([x1, y1, x2, y2], fill=color, outline=(255, 255, 255))
            elif cls_id == 1:
                draw.ellipse([x1, y1, x2, y2], fill=color, outline=(255, 255, 255))
            else:
                draw.polygon([(x1 + w // 2, y1), (x2, y2), (x1, y2)], fill=color)

            cx = (x1 + 0.5 * w) / self.img_size
            cy = (y1 + 0.5 * h) / self.img_size
            boxes.append([cx, cy, w / self.img_size, h / self.img_size])
            labels.append(cls_id)

        img_t = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "orig_size": torch.tensor([self.img_size, self.img_size], dtype=torch.int64),
        }
        return img_t, target


def collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return images, targets
