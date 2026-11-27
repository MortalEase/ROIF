# Third-party notices

Copyright 2026 Xiangyu Qi. Original ROIF contributions are licensed under the [Apache License 2.0](LICENSE). Third-party material retains its original copyright and license.

## Source attribution

| Source | Use in ROIF | License |
| --- | --- | --- |
| [DEIM](https://github.com/ShihuaHuang95/DEIM) | `integrations/deim.py` adapts the encoder forward pass to replace selected interaction blocks while retaining input projection and FPN/PAN. The DEIM detection configurations are based on the host training configuration. | Apache-2.0 |
| [D-FINE](https://github.com/Peterande/D-FINE) | DEIM identifies D-FINE as the upstream source of the adapted encoder code. | See the upstream license and source notices. |
| [U-Bench](https://github.com/FengheTan9/U-Bench) | The TransUNet and MobileUViT adapters use the external host implementations from U-Bench. | The U-Bench repository uses Apache-2.0. Individual models retain the licenses and notices of their original sources. |

The adapted DEIM code retains the following notices:

```text
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
```

## External dependencies

| Dependency | Use in ROIF | License |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) | Core implementation and host adapters | BSD-style; see the installed version for component notices. |
| [torchvision](https://github.com/pytorch/vision) | ViT host | BSD-3-Clause |
| [PyYAML](https://github.com/yaml/pyyaml) | Configuration examples | MIT |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLO host | AGPL-3.0 or a separately obtained commercial license. |
| [BiFormer](https://github.com/rayleizhu/BiFormer) | BRA comparison | MIT |
| [DAT](https://github.com/LeapLabTHU/DAT) | DAT comparison | Apache-2.0; see the upstream source for embedded notices. |

The Apache-2.0 license for ROIF does not replace the terms applicable to a combined work using Ultralytics. The applicable AGPL-3.0 or commercial license governs that use and distribution.

This repository does not distribute the external host frameworks, clinical images, annotations, patient information, or model weights. The ROIF code license does not grant rights to these materials or to third-party trademarks.
