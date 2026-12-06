# 🎆 Our paper has been accepted by AAAI-27! 🎆

**Beyond Cross-Modal Consistency: Discrepant Evidence Preservation for Infrared and Visible Image Fusion**

Yu Fu, Meng Huang, An Wang, Chen Chen, Cheng Chen, Enguang Zuo, Xiaoyi Lv, Min Li

*Accepted to the AAAI-27 Main Technical Track*

---

## Overview

**DEP-Fuse** is an infrared and visible image fusion framework built around **Discrepant Evidence Preservation**.

Existing fusion methods are trained mainly on cross-modal consistency constraints and overall reconstruction
objectives. Such objectives strengthen shared structures, but they can also weaken information that is strong in
only one modality — a local thermal target, a weak edge, a fine texture. We call this information
**Discrepant Evidence (DE)**, and its weakening during cross-modal interaction **Feature Dilution (FD)**.

DEP-Fuse preserves DE through three components:

| Component | Full name | Role |
|---|---|---|
| **CES** | Complementary Evidence Selection | keeps both positive- and negative-similarity response candidates |
| **ACR** | Adaptive Complementary Rebalancing | rebalances their contributions with a channel-level gate |
| **DDP** | Discrepant Detail Preservation | aggregates structural features by averaging and detail features by pointwise maximum |

---

## Repository structure

```text
DEPFuse/
  depfuse.pth              Pretrained weights (MSRS-trained)
  train.py                 Training entry
  test.py                  Testing / inference entry
  options.py               Command-line options for test.py
  requirements.txt         Python dependencies
  modules/                 DEP-Fuse network modules
  utils/                   Image loading, loss and utility functions
  test_data/               Sample test images (vi/ and ir/)
  outputs/                 Fusion results for the four sample pairs
```

---

## Environment

Python **3.10.11**.

```bash
pip install -r requirements.txt
```

---

## Data layout

Visible and infrared images must share the same file names, one pair per name:

```text
data/
  vi/
    1.png   2.png   3.png   4.png
  ir/
    1.png   2.png   3.png   4.png
```

Training follows the same convention (`--train_vi_dir` / `--train_ir_dir`).
We train on the MSRS training split and evaluate on LLVIP, M³FD, MSRS and TNO.

---

## Training

```bash
python train.py \
  --train_vi_dir ./data/train/vi \
  --train_ir_dir ./data/train/ir \
  --save_dir ./checkpoints \
  --epochs 100 --batch_size 4 --lr 1e-4
```

---

## Testing

```bash
python test.py \
  --ckpt_path ./depfuse.pth \
  --vi_path ./test_data/vi \
  --ir_path ./test_data/ir \
  --out_path ./outputs
```

Fused images are written to `--out_path`. The fusion results for the four provided sample pairs are already
stored in `outputs/`, so the released weights can be verified without any additional data.

---

## Citation

```bibtex
@inproceedings{fu2027depfuse,
  title     = {Beyond Cross-Modal Consistency: Discrepant Evidence Preservation for Infrared and Visible Image Fusion},
  author    = {Fu, Yu and Huang, Meng and Wang, An and Chen, Chen and Chen, Cheng and Zuo, Enguang and Lv, Xiaoyi and Li, Min},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

---

## License

Released under the **MIT License**. See [LICENSE](LICENSE) for details.
