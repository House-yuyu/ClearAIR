<div align="center">

## :fire: ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration (AAAI'2026)

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2601.02763)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
![Visitors](https://visitor-badge.laobi.icu/badge?page_id=House-yuyu.ClearAIR)

</div>

---

This is the official PyTorch codes for the paper:

>**ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration**<br>  
>[Xu Zhang<sup>1</sup>](https://house-yuyu.github.io/), [Huan Zhang<sup>2</sup>](https://scholar.google.com.hk/citations?user=bJjd_kMAAAAJ&hl=zh-CN), [Guoli Wang<sup>3</sup>](https://scholar.google.com.hk/citations?user=z-25fk0AAAAJ&hl=zh-CN), [Qian Zhang<sup>3</sup>](https://scholar.google.com.hk/citations?user=pCY-bikAAAAJ&hl=zh-CN), [Lefei Zhang<sup>1📧</sup>](https://scholar.google.com.hk/citations?user=BLKHwNwAAAAJ&hl=zh-CN)<br>
><sup>1</sup>Wuhan University, <sup>2</sup>Guangdong University of Technology, <sup>3</sup>Horizon Robotics<br>
><sup>📧</sup>Corresponding author.

![motivation_img](fig/motivation.png)

:star: If ClearAIR is helpful to your images or projects, please help star this repo. Thank you! :point_left:

<div align="center">
<table>
  <tr>
    <td align="center"><img src="fig/demo_dehaze.gif" width="270"/><br/><sub><b>Dehazing</b></sub></td>
    <td align="center"><img src="fig/demo_derain.gif" width="270"/><br/><sub><b>Heavy Rain &amp; Haze</b></sub></td>
    <td align="center"><img src="fig/demo_desnow.gif" width="270"/><br/><sub><b>Desnowing</b></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="fig/demo_raindrop.gif" width="270"/><br/><sub><b>Raindrop Removal</b></sub></td>
    <td align="center"><img src="fig/demo_lowlight.gif" width="270"/><br/><sub><b>Low-Light Enhancement</b></sub></td>
    <td align="center"><img src="fig/demo_composite.gif" width="270"/><br/><sub><b>Composite (Low + Haze + Snow)</b></sub></td>
  </tr>
</table>
</div>


## Overview

ClearAIR follows the coarse-to-fine human-visual-perception order described in the paper:
global quality assessment (**How**), semantic region awareness (**Where**), local degradation recognition
(**What**), then internal-clue reuse for fine details.

![model_img](fig/model.png)


## Installation

Python 3.10+ and PyTorch 2.5.1+ are recommended. Use an isolated environment and
install a PyTorch build appropriate for your CUDA runtime first:

```bash
git clone https://github.com/House-yuyu/ClearAIR.git
cd ClearAIR
conda create -n clearair python=3.11 -y
conda activate clearair
# Install the desired torch/torchvision CUDA build, then:
bash scripts/setup_real_aux.sh
```

`setup_real_aux.sh` pins `transformers==4.46.3`, installs the official DA-CLIP and SAM2 repositories, applies
small device/PyTorch compatibility patches, and downloads approximately 18GB of frozen checkpoints into
`pretrained/`:

```text
pretrained/
├── DeQA-Score-Mix3/                  # 8B DeQA, four safetensors shards
├── daclip/daclip_ViT-B-32.pt
└── sam2/sam2.1_hiera_tiny.pt
```

The external repositories and weights are intentionally ignored by git. Their upstream sources are
[`zhiyuanyou/DeQA-Score`](https://github.com/zhiyuanyou/DeQA-Score),
[`facebookresearch/sam2`](https://github.com/facebookresearch/sam2), and
[`Algolzw/daclip-uir`](https://github.com/Algolzw/daclip-uir).

Validate the package and a complete forward/loss/backward path on CPU:

```bash
python -m clearair.smoke_test --quick --device cpu
python -m unittest discover -s tests -v
```

The full smoke test uses the paper-scale 256x256 configuration and is intentionally more demanding:

```bash
python -m clearair.smoke_test --device cuda
```


## Training

The defaults follow the paper's optimizer and crop settings: AdamW, learning rate `2e-4`, batch size `4`,
and 300K iterations. Train ClearAIR using:

```bash
clearair-train \
  --data-root /path/to/aioir_data \
  --degradations denoise dehaze derain \
  --save-dir checkpoints/three_deg \
  --device cuda

clearair-train \
  --benchmark allweather \
  --data-root /path/to/AllWeather \
  --save-dir checkpoints/allweather \
  --device cuda

clearair-train \
  --benchmark cdd11 \
  --data-root /path/to/CDD-11 \
  --save-dir checkpoints/cdd11 \
  --device cuda
```

DeQA is loaded in NF4 by default. On a multi-GPU machine the frozen models can be placed on a separate GPU:

```bash
clearair-train --device cuda:0 --aux-device cuda:1 \
  --data-root /path/to/aioir_data --degradations denoise dehaze derain
```

If one GPU cannot hold the paper batch size, reduce `--batch-size` or move auxiliaries to another GPU.

Useful options:

```bash
clearair-train --help
```


## Pretrained Weights

Pretrained weights are available via **Baidu Netdisk**:

- **Baidu Netdisk:** [Download](https://pan.baidu.com/s/1Mv5o0KPOjlMB-MhF4HcYtQ)
- **Extraction code:** 96q7


## Inference

The inference command accepts a single image or a directory of images:

```bash
clearair-infer \
  --checkpoint checkpoints/AIO-3D.pth \
  --input /path/to/degraded_images \
  --output outputs/restored \
  --device cuda
```


## Evaluation

Install the evaluation dependency (`pip install -e ".[evaluation]"`) and run whole-image evaluation (`TableMean_5Col` reports the 5-column average in Tables 2 and 3):

```bash
# Three-task (BSD68 sigma=15/25/50, Rain100L, SOTS-Outdoor)
clearair-eval --adair-protocol \
  --checkpoint checkpoints/AIO-3D.pth \
  --data-root /path/to/AiOIR --degradations denoise dehaze derain

# Five-task (+ GoPro, LOLv1)
clearair-eval --adair-protocol \
  --checkpoint checkpoints/AIO-5D.pth \
  --data-root /path/to/AiOIR --degradations denoise dehaze derain deblur lowlight

# All-Weather (Snow100K-S/L, Outdoor-Rain, RainDrop)
clearair-eval --protocol allweather \
  --checkpoint checkpoints/AIO-AW.pth \
  --data-root /path/to/AllWeather

# CDD-11
clearair-eval --protocol cdd11 \
  --checkpoint checkpoints/AIO-CDD11.pth \
  --data-root /path/to/CDD-11
```


## Frozen Visual Priors

- **DeQA** (`DeQA-Score-Mix3`) provides global quality embeddings for overall assessment.
- **SAM2** (`SAM2.1 Hiera-Tiny`) generates region-level semantic masks with training-time mask dropout.
- **DA-CLIP** (`ViT-B/32`) extracts content and degradation embeddings for task recognition.

All three priors remain frozen and excluded from the released ClearAIR checkpoints.


## License

This code is released under the [MIT License](LICENSE).


## :book: Citation

If you find our repo useful for your research, please consider citing our paper:

```bibtex
@article{ClearAIR,
title={ClearAIR: A Human-Visual-Perception-Inspired All-in-One Image Restoration}, volume={40}, 
number={15}, 
journal={Proceedings of the AAAI Conference on Artificial Intelligence}, 
author={Zhang, Xu and Zhang, Huan and Wang, Guoli and Zhang, Qian and Zhang, Lefei}, 
year={2026}, 
month={Mar.}, 
pages={12861–12869} 
}
```


## :postbox: Contact

If you have any questions, please feel free to reach us out at <a href="mailto:zhangx0802@whu.edu.cn">zhangx0802@whu.edu.cn</a>.

<div align="center">

</div>
