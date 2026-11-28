<img width="144" height="144" alt="Whisper Logo" src="https://github.com/user-attachments/assets/c76a10d1-3e2d-4324-bbd0-f7256656b61e" />

# Whisper: Simple Semantic Guidance for Multi-Granularity Medical Image Understanding

Official implementation (submitted to *IEEE Transactions on Medical Imaging*).

WHISPERs is a **from-scratch** multi-task Vision Transformer (ViT-B/16) that couples standard classification with a semantic bridging pathway:

- a **DEC clustering branch** discovers label-free structure in image features,
- a **semantic bridge** aligns this structure with textual class semantics via cross-modal attention over medical term anchors,
- a **fixed gating rule** fuses the two into a second, class-readable prediction head.

The bridge head matches the direct classification head on both datasets, so the interpretable pathway is obtained **at no accuracy cost and without any large-scale pretraining**.

## Repository Structure

```
├── models/          # ViT, Bridge, DEC branch
├── training/        # training entry points (WHISPERs & baselines), trainer
├── evaluation/      # classification + deletion/insertion faithfulness, per-class metrics
├── anchors/         # text-prototype construction (term+description anchors, M = 3 per class)
├── configs/         # winner configurations and all ablation sweeps
├── results/         # all tables reported in the paper (CSV)
├── figures/         # scripts reproducing Fig. 2 (attention maps) and Fig. 3 (anchor geometry)
└── checkpoints/     # links to pretrained winner checkpoints
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

**Train WHISPERs (laryngeal winner configuration):**

```bash
python training/main.py --config configs/laryngeal_winner.yaml \
  --data_root <PATH_TO_LARYNGEAL> --seed 42
```

**Train the from-scratch ViT baseline:**

```bash
python training/main_baseline.py --data_root <PATH_TO_LARYNGEAL> --seed 42
```

**Evaluate classification + faithfulness (deletion/insertion):**

```bash
python evaluation/evaluate_dual.py --ckpt <CKPT_DIR> --data_root <PATH>
```

**Reproduce the figures:**

```bash
python figures/fig2_heatmaps.py ...          # Fig. 2 attention maps
python figures/fig3_anchor_geometry.py ...   # Fig. 3 anchor-geometry boxplot
```




## Citation

If you find this work useful, please cite:

```bibtex
@article{
  title   = {Whisper: Semantic-Guided Multi-Granularity Learning for Medical Image Classification},
  author  = {Zhen Jiang, Yan Zhang, Shuxin Yin, Zhaoyan Yu, Liang Sun},
  journal = {},
  year    = {2026}
}
```

## License

[Apache License 2.0](LICENSE)

## Disclaimer

This software is intended for research purposes only and has not been approved for clinical use. The authors make no warranties regarding the accuracy or reliability of the model outputs for any medical application.
