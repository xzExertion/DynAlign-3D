# DynAlign-3D

**Dynamic Geometry-Guided Cross-Modal Alignment for Open-Vocabulary 3D Object Detection**

Xiaozheng Gan, Chengtian Song, Keyu Xu, Mengqian Deng, and Yue Xie

DynAlign-3D transfers semantic knowledge from pretrained vision-language models to a 3D detector through progressive, reliability-aware cross-modal alignment. It localizes 3D objects and assigns semantic labels using an open vocabulary specified by text prompts. Training uses auxiliary image supervision, and inference uses only a point cloud and text prompts.

## Method

DynAlign-3D uses a 3DETR backbone to generate category-independent 3D proposals. Five components guide cross-modal learning:

| Component | Role |
| --- | --- |
| Geometry-Guided Spatial Purification (GSP) | Filters geometrically unreliable 2D–3D correspondences before feature interaction. |
| Multi-Level Context Fusion (MLCF) | Enriches object representations with complementary view-level context. |
| Variational Object-Focusing Alignment (VO-FA) | Models feature uncertainty and performs object-focused, text-guided alignment. |
| Batch-Dynamic Text-Cross Contrastive Learning (DTCC) | Adapts instance selection and weighting for contrastive learning to sample reliability. |
| Rank-aware Adaptive Self-Distillation (RASD) | Adjusts the weight and temperature of teacher supervision according to proposal reliability. |

## Benchmark results

The manuscript reports mAP at a 3D IoU threshold of 0.25, averaged over 20 evaluated categories on each indoor benchmark.

| Method | SUN RGB-D mAP@0.25 (%) | ScanNetV2 mAP@0.25 (%) |
| --- | ---: | ---: |
| OV-3DET (baseline) | 20.46 | 18.02 |
| **DynAlign-3D** | **21.66** | **20.39** |

## Data and experimental setup

- **Datasets:** [SUN RGB-D](https://rgbd.cs.princeton.edu/) and [ScanNetV2](https://www.scan-net.org/).
- **Detector:** 3DETR with 128 object queries for category-independent proposal generation.
- **Training:** The 3D localization branch is supervised with pseudo 3D bounding boxes from 2D-guided localization. Pretrained vision-language encoders provide cross-modal supervision.
- **Optimization:** AdamW with cosine learning-rate decay, an initial learning rate of `1e-4`, weight decay of `0.1`, and contrastive temperature of `0.1`. The training schedule follows the corresponding baseline configuration.
- **Hardware:** The reported experiments used two NVIDIA GeForce RTX 4090 GPUs.
- **Inference:** Provide a scene point cloud and category text prompts. The auxiliary image branch is removed for inference.

## Code and checkpoints

Installation, dataset preprocessing, training, evaluation, and checkpoint instructions are pending. The settings above document the experiments reported in the manuscript.

## Citation

```bibtex
@unpublished{gan_dynalign3d,
  title  = {{DynAlign-3D}: Dynamic Geometry-Guided Cross-Modal Alignment for Open-Vocabulary 3D Object Detection},
  author = {Gan, Xiaozheng and Song, Chengtian and Xu, Keyu and Deng, Mengqian and Xie, Yue},
  note   = {Manuscript}
}
```
