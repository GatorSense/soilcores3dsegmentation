# Visualizing and Quantifying Plant Root Distribution in Soils: A CT Scan and Artificial Intelligence Approach

This repository provides tools to segment plant roots in 3D soil core CT scans using deep learning, extract root topology metrics (length by diameter range), and evaluate model performance against ground truth measurements.

This is the official code for the paper:

> Jose F. Ruiz-Munoz, Fernando Torralbo, Ashish B. Rajurkar, Alina Zare, Felix B. Fritschi. **Visualizing and quantifying plant root distribution in soils: A CT scan and artificial intelligence approach.** *Computers and Electronics in Agriculture*, 259, 112760 (2027). [https://doi.org/10.1016/j.compag.2026.112760](https://doi.org/10.1016/j.compag.2026.112760)

## Procedures

| Script | Description | Guide |
|---|---|---|
| `soilcore_gui.py` | Interactive GUI — load NIfTI scans, run segmentation, apply thresholds, and extract root topology | [READMEgui.md](READMEgui.md) |
| `train.py` | Train a new segmentation model (UNet, UNETR, DynUNet, SegResNet) on labeled soil core data | [READMEtrain.md](READMEtrain.md) |
| `ComputeMetrics.py` | Evaluate model predictions against ground truth root length measurements | [READMEeval.md](READMEeval.md) |

## Environment Setup

```bash
conda create -n soilcores python=3.10
conda activate soilcores
pip install -r requirements.txt
```

Requires CUDA 12.1 (`torch==2.1.0+cu121`). Pre-trained model weights go in `models/`.

## Citation

If you use this code, please cite:

```bibtex
@article{RuizMunoz2027roots,
  title   = {Visualizing and quantifying plant root distribution in soils: A CT scan and artificial intelligence approach},
  author  = {Ruiz-Munoz, Jose F. and Torralbo, Fernando and Rajurkar, Ashish B. and Zare, Alina and Fritschi, Felix B.},
  journal = {Computers and Electronics in Agriculture},
  volume  = {259},
  pages   = {112760},
  year    = {2027},
  doi     = {10.1016/j.compag.2026.112760}
}
```
