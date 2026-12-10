# Open-set lesion segmentation: rejecting non-disease leaf damage

Code for the paper *Not every lesion is a disease: open-set lesion segmentation that rejects
non-disease leaf damage* (manuscript in preparation).

A closed-set lesion segmenter labels insect, hail or other damage as one of its known diseases and
inflates the severity it reports. This repository trains a phone-sized segmenter with
outlier-synthesis, scores each predicted lesion by DINOv2 patch-feature distance to known lesions,
and reports disease severity from the kept lesions only.

![pipeline](fig2_pipeline.png)

## Data (public, not redistributed here)

| Track | Dataset | Licence |
|---|---|---|
| A (coffee) | BRACOL, GitHub `esgario/lara2018` | MIT |
| B train | Kaggle `fakhrealam9537/leaf-disease-segmentation-dataset` | CC0 |
| B pest-only test | Tuta absoluta tomato, Zenodo 4305416 | CC BY 4.0 |
| B pest-only test | Soybean pests, Mendeley Data `bycbh73438` | CC BY 4.0 |

`p4_00_data_setup.py` finds these by content and builds the splits (seed 0; leaf miner,
rust and brown leaf spot are held out in turn as the unknown stress).

## Scripts

The scripts were run as Kaggle notebooks (`# %%` cells; `mknb.py` converts them to `.ipynb`).

| Script | Purpose |
|---|---|
| `p4_00_data_setup.py` | build splits for Track A and B |
| `p4_01_pilot.py` | closed-set pilot: how much leaf-miner damage is called disease |
| `p4_02_*`, `p4_03_*` | training recipes (closed, DRAEM-style synthetic outliers) and evaluation |
| `p4_04_splits.py` | benchmark on the three held-out stresses |
| `p4_05_*`, `p4_11_evalB.py` | Track B (other crops, pest-only photos) |
| `p4_06_*`, `p4_07_ablation.py`, `p4_09_final.py` | DINOv2 lesion novelty, fusion, backbone size and k |
| `p4_08_convnext.py` | second architecture (ConvNeXt-T) |
| `p4_10_*`, `phone_bench_p4.py` | TFLite export, quantisation check, on-phone timing |
| `p4_11_final2.py` | QuickGELU fine-tune, severity guard table |
| `p4_12_figures.py` | paper figures |

## Citation

Citation details will be added when the paper is available.

## Licence

MIT, see `LICENSE`. The datasets keep their own licences.
