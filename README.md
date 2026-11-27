# ROIF: Region-Priority Interaction and Feature Reinjection for Biomedical Image Analysis

ROIF selects regions from a two-dimensional feature map, applies attention independently within each region, and reinjects the updates into the dense feature map. The PyTorch implementation is in [roif.py](roif.py); model adapters and detection configurations are in [integrations](integrations/) and [configs](configs/).

## Installation

Use Python 3.10 and install the core dependencies:

```bash
python -m pip install -r requirements.txt
```

Install each host framework in its own environment and make this repository importable on `PYTHONPATH`.

## Standalone use

```python
import torch
from roif import MatchedInteractionBlock

block = MatchedInteractionBlock(
    d_model=128,
    nhead=8,
    num_layers=1,
    dim_feedforward=512,
    dropout=0.0,
    activation="gelu",
    spec={"type": "roif", "args": {
        "roi_mode": "topk", "roi_size": 9, "topk_k": 2, "use_peg": False,
    }},
)
enhanced = block(torch.randn(2, 128, 20, 20))
```

Both the input and output have shape `(B, C, H, W)`. The region selectors are TopK (`topk`), bilateral heatmap (`heatmap`, HM), and soft affine (`soft_affine`, SA). HM smooths the response with a 5 x 5 mean filter by default and falls back to the corresponding half-map center when its peak response is below the threshold (default 0.2). SA uses a shared orientation and scale from whole-map moments and one center per half. Its inverse-warped updates are summed. Axis-aligned windows average updates in overlapping areas.

Comparison selectors include random selection (`random`), spatial finite differences (`gradient`), fixed bilateral centers (`fixed_bilateral`), and a grid of windows covering the feature map (`uniform_window`). ScatterOnly retains region sampling, projections, and reinjection while bypassing local attention and PEG. Its attention parameters remain registered. In the DEIM adapter, host position embeddings are sampled with the same region geometry as the features.

## FHN-X detection

FHN-X v1 is not distributed with this repository due to patient privacy and ethical restrictions. Requests for access must be submitted to the authors and are subject to ethics approval. For a custom detection dataset, use the directory layout below with COCO annotations and update the dataset paths and class settings in the configurations.

```text
data/custom-dataset/
  images/{train,val,test}/
  annotations/{train,val,test}.json
```

### DEIM

Use the official [DEIM repository](https://github.com/ShihuaHuang95/DEIM) at commit `09d35d5`. The main ROIF configuration uses DEIM-n at P5 with TopK=2, a 9 x 9 region, 8 heads, interaction width 128, and PEG disabled. The base configuration uses 160 epochs, batch size 4, and 640 x 640 inputs. DEIM selects the flat-cosine schedule with a 2,000-iteration warm-up. Use seeds 42, 0, and 1 for the three-run protocol.

```bash
export PYTHONPATH="$PWD:/path/to/DEIM${PYTHONPATH:+:$PYTHONPATH}"
python -m integrations.deim -c configs/deim_n_fhnv1_roif.yml \
  --seed 42 --output-dir runs/deim_n_roif_s42
```

Select checkpoints on the validation split. To evaluate the selected checkpoint on the test split:

```bash
python -m integrations.deim -c configs/deim_n_fhnv1_roif.yml \
  --test-only --resume runs/deim_n_roif_s42/best_stg2.pth \
  -u val_dataloader.dataset.img_folder=data/custom-dataset/images/test \
     val_dataloader.dataset.ann_file=data/custom-dataset/annotations/test.json
```

The BRA and DAT comparisons use their official upstream implementations:

| Configuration | Upstream checkout | Environment variable | Python dependencies |
| --- | --- | --- | --- |
| [deim_n_fhnv1_bra.yml](configs/deim_n_fhnv1_bra.yml) | [BiFormer](https://github.com/rayleizhu/BiFormer) (`1697bbbe`) | `ROIF_BIFORMER_ROOT` | `einops` |
| [deim_n_fhnv1_dat.yml](configs/deim_n_fhnv1_dat.yml) | [DAT](https://github.com/LeapLabTHU/DAT) (`32173fc`) | `ROIF_DAT_ROOT` | `einops`, `timm` |

Set the corresponding variable to the root of the local upstream checkout, then pass the comparison configuration to the same DEIM entry point.

### YOLO

The YOLO experiments used Ultralytics 8.4.27, PyTorch 2.3.1, and torchvision 0.18.1. Provide a YOLO data YAML with `train`, `val`, and `test` paths. The example configuration uses TopK=2 at P5, a 7 x 7 region, 4 heads, and interaction width 48.

```python
import yaml
from ultralytics import YOLO
from integrations.yolo import ROIFTrainer

with open("configs/yolo26n_fhnv1.yml", encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
ROIFTrainer.roi_args = config["roi"]
YOLO("yolo26n.pt").train(trainer=ROIFTrainer, seed=42, **config["train"])
```

`ROIFTrainer` replaces the P5 C2PSA block before creating the optimizer. Initialize training from the base weights.

## Segmentation and classification

The segmentation adapters use the [U-Bench](https://github.com/FengheTan9/U-Bench) model implementations. Add its `models` directory to `PYTHONPATH` to import `Hybrid.TransUnet` and `Hybrid.MobileUViT`. `TransUnetROIF` places ROIF at P4 by default and retains the ResNetV2 encoder and decoder. `MobileUViTROIF` replaces the Transformer bottleneck while retaining the encoder, adaptive LGL blocks, and decoder. Use the corresponding host framework for data loading, training, and evaluation.

The ViT adapter uses torchvision. The `6g6r` configuration uses six global ViT blocks followed by six ROIF blocks. The classifier reads the mean of the normalized patch tokens.

```python
from torchvision.models import vit_b_16
from integrations.vit import ROIFViT

model = ROIFViT(
    vit_b_16(weights=None, num_classes=2),
    layer_modes=["g"] * 6 + ["r"] * 6,
    roi_args={
        "roi_mode": "topk",
        "roi_size": 7,
        "nhead": 12,
        "dim_feedforward": 512,
        "dropout": 0.0,
        "use_peg": True,
        "roi_kwargs": {"topk_k": 1},
    },
)
```

## License

ROIF is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and dependency licenses. This repository does not include datasets or model weights.
