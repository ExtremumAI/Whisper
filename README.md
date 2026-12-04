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
├── models/          # ViT-B/16 backbone, Layer3Bridge v2, DEC branch
├── training/        # training entry points (WHISPERs & baselines), trainer
├── evaluation/      # classification + deletion/insertion faithfulness, per-class metrics
├── anchors/         # text-prototype construction (term+description anchors, M = 3 per class)
├── configs/         # winner configurations and all ablation sweeps
├── results/         # all tables reported in the paper (CSV)
├── figures/         # scripts reproducing Fig. 2 (attention maps) and Fig. 3 (anchor geometry)
└── splits/          # exact Kvasir train / val / test file lists used in the paper
```

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

- **Kvasir**: download from the official site (https://datasets.simula.no/kvasir/) and arrange as `DATA_ROOT/<class_name>/*.jpg`. We use an 8:1:1 split (6,400 / 800 / 800; 800 / 100 / 100 per class) and evaluate on the validation split; the exact train / val / test file lists used in the paper are provided in [`splits/`](splits/).

## Quick Start

**Train WHISPERs (Kvasir winner configuration):**

```bash
python training/main.py --config configs/kvasir_winner.yaml \
  --data_root <PATH_TO_KVASIR> --split_dir splits/ --seed 42
```

**Train the from-scratch ViT baseline:**

```bash
python training/main_baseline.py --data_root <PATH_TO_KVASIR> \
  --split_dir splits/ --seed 42
```

To train on your own dataset (e.g., laryngeal images), use `configs/laryngeal_winner.yaml` and point `--data_root` to your data; all configurations transfer unchanged.

**Evaluate classification + faithfulness (deletion/insertion):**

```bash
python evaluation/evaluate_dual.py --ckpt <CKPT_DIR> --data_root <PATH>
```

**Reproduce the figures:**

```bash
python figures/fig2_heatmaps.py ...          # Fig. 2 attention maps
python figures/fig3_anchor_geometry.py ...   # Fig. 3 anchor-geometry boxplot
```

## Anchors and the Full Encoder Table

- The complete **term + description anchor lists** used for both datasets are defined in [`anchors/`](anchors/).
- The **full metrics of all 6 text encoders × 2 anchor styles**, including the random-embedding control, are provided in [`results/encoder_full_table.csv`](results/encoder_full_table.csv). (Random-control classification and faithfulness numbers come from the plain and `_rollout` run groups, respectively.)

## Citation

```bibtex
@article{whispers,
  title   = {WHISPERs: Semantic-Guided Multi-Task Learning for Interpretable Medical Image Classification},
  author  = {Jiang Zhen， and Zhang, Yan and Zhao, Meng and Cui, Xiaobo and Sun, Liang},
  journal = {IEEE Transactions on Medical Imaging},
  note    = {submitted},
  year    = {2026}
}
```

## 9. Contact

Questions: sunliang@sdfmu.edu.cn (corresponding authors), or open an issue.

## License

(Http://www.apache.org/licenses/LICENSE-2.0) — see [LICENSE](LICENSE).ded for research purposes only and has not been approved for clinical use. The authors make no warranties regarding the accuracy or reliability of the model outputs for any medical application.
