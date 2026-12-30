# Third-Party Licenses, Pretrained Models, and Architectural Attributions

The original **SharpDEIM** source code in this repository is licensed under the **Apache License 2.0** (see [LICENSE](./LICENSE)).
However, SharpDEIM builds upon pretrained foundation models, open-source libraries, and architectural concepts from prior research. Users must comply with the respective licenses below when training, distributing weights, or deploying SharpDEIM.

---

## 1. Pretrained Foundation Models & Weights

| Model / Asset | Source / Organization | License | Notes & Compliance |
| :--- | :--- | :--- | :--- |
| **DINOv3** (`vit_small_patch16_dinov3.lvd1689m`, `vit_base_patch16_dinov3.lvd1689m`) | Meta AI (`facebookresearch/dinov3`) | **DINOv3 License** (Custom Meta License) | Covers DINOv3 pretrained weights and materials. Commercial use is permitted under Meta's DINOv3 License terms, subject to trade control, attribution, and EULA acceptance when downloading weights. See: https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md |

> **Important:** When redistributing SharpDEIM checkpoints trained with pretrained DINOv3 weights, you must include the Meta **DINOv3 License** notice and comply with its distribution terms.

---

## 2. Referenced & Inspired Architectures / Methods

The modules in `code/` are clean-room PyTorch implementations inspired by the following published works. If you use or adapt official code/weights from these repositories, their respective licenses apply:

| Architecture / Method | Official Repository / Paper | License | Components Referenced in SharpDEIM |
| :--- | :--- | :--- | :--- |
| **DEIM / DEIMv2** | `Intellindust-AI-Lab/DEIM` & `Intellindust-AI-Lab/DEIMv2` | **DEIMv2 Custom License** (Non-commercial / Research; commercial use requires separate license from Intellindust AI Lab) | Dense matching concepts, Matchability-Aware / VFL alignment, No-Aug final-stage training schedule, DINOv3-based real-time DETR extension |
| **RT-DETR** | `lyuwenyu/RT-DETR` (Baidu) | **Apache License 2.0** | Hybrid Encoder (AIFI + CCFM with CSPRepLayer), IoU-aware Query Selection, Contrastive Denoising (CDN) |
| **D-FINE** | `Peterande/D-FINE` | **Apache License 2.0** | Iterative bounding box refinement & localization concepts |
| **Deformable DETR** | `fundamentalvision/Deformable-DETR` (SenseTime) | **Apache License 2.0** | Multi-Scale Deformable Attention (`MSDeformableAttention`), Look-Forward-Twice box refinement |
| **NWD (Normalized Wasserstein Distance)** | Wang et al., *A Normalized Gaussian Wasserstein Distance for Tiny Object Detection* (arXiv:2110.13389) | **Academic / Research Reference** | `normalized_wasserstein_distance` loss & matcher cost for tiny/small objects |

---

## 3. Core Software Dependencies

| Library | Repository | License |
| :--- | :--- | :--- |
| **PyTorch** | `pytorch/pytorch` | **BSD-3-Clause License** |
| **torchvision** | `pytorch/vision` | **BSD-3-Clause License** |
| **timm** (PyTorch Image Models) | `huggingface/pytorch-image-models` | **Apache License 2.0** |
| **SciPy** | `scipy/scipy` | **BSD-3-Clause License** |
| **Pillow** | `python-pillow/Pillow` | **MIT-CMU License** |

---

## 4. Citation Notice (For Academic Research)

If you publish results using **SharpDEIM**, please cite the foundational works whose architectures, loss functions, or pretrained weights are used:
- **DINOv3** (Meta AI)
- **DEIM & DEIMv2** (Huang et al., Intellindust AI Lab)
- **RT-DETR** (Zhao et al.)
- **Deformable DETR** (Zhu et al.)
- **Normalized Gaussian Wasserstein Distance (NWD)** (Wang et al.)
