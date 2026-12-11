# Waste Image Classification
[![CI](https://github.com/maryam843/waste-image-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/maryam843/waste-image-classification/actions/workflows/ci.yml)

Sorting recyclables by hand is slow, and a photo-based sorter is only useful if it is accurate. This project compares three neural networks that sort photos of glass, metal, paper and plastic, and uses Grad-CAM heat maps to show what each one looks at.

## Key results

- **Transfer learning works best:** a frozen ResNet-18 reaches 0.843 test accuracy, against 0.510 for a simple pixel baseline.
- **A small CNN beats a much bigger fully connected network:** 0.780 against 0.664, with about 200 times fewer parameters.
- **Live demo:** upload a photo on [Hugging Face](https://huggingface.co/spaces/Maryamdafc/waste-image-classification) and see the top 3 classes with a heat map.

![Grad-CAM heat maps from the SmallCNN and the frozen ResNet-18 on six TrashNet test photos](figures/gradcam.png)

**Tools:** Python, PyTorch, torchvision, scikit-learn, Matplotlib, Gradio, Hugging Face Spaces, Google Colab, pytest, GitHub Actions

## Data

- **Source:** [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT licence), 4 of its 6 classes.
- Exact duplicate photos with conflicting labels are removed, and the train, validation and test split is committed as image hashes only.
- The images are not in this repo; `python -m waste_cls.cli prepare-data` downloads them.

## Approach

1. Fixed the data: pinned download, de-duplication and a committed split, the same on every run.
2. Set simple baselines first: majority class and logistic regression on pixels.
3. Trained three networks: my original fully connected network, a small CNN from scratch and a frozen ResNet-18.
4. Made every choice on the validation set; each model is scored on the test set once, over 3 seeds.
5. Explained the predictions with Grad-CAM and galleries of wrong predictions.

## Limitations

- Trained on studio photos of single items, so it is not reliable on real bins or cluttered photos.
- The test set is small, and the ResNet-18 lead over the small CNN is borderline.
- The ResNet-18 backbone is frozen; fine-tuning was not tested.

<details>
<summary>Full results</summary>

<!-- RESULTS:START -->
| Model | Test accuracy | Test macro F1 | 95 % Wilson CI for accuracy | Parameters (trainable) | Train time per run |
|---|---|---|---|---|---|
| Majority class | 0.299 | 0.115 | 0.250 to 0.353 | n/a | n/a |
| Logistic regression, 64x64 pixels | 0.510 | 0.493 | 0.454 to 0.566 | n/a | n/a |
| DNN [512,256,128] (original network) | 0.664 +/- 0.012 | 0.650 +/- 0.012 | 0.595 to 0.725 (widest over seeds) | 77,237,380 (77,237,380) | 81 s |
| SmallCNN (from scratch) | 0.780 +/- 0.005 | 0.775 +/- 0.005 | 0.724 to 0.828 (widest over seeds) | 389,924 (389,924) | 243 s |
| ResNet-18, frozen backbone (reference) | 0.843 +/- 0.007 | 0.841 +/- 0.007 | 0.789 to 0.885 (widest over seeds) | 11,178,564 (2,052) | 139 s |

Test set: 298 images. Networks: mean +/- sd over seeds 0, 1, 2. GPU: Tesla T4. Split hash: `479be6bb4d52`.

Run environment (recorded in results.json): Python 3.13.15, torch 2.11.0+cu128, torchvision 0.26.0+cu128.
<!-- RESULTS:END -->

Checked in CI by `scripts/check_readme_claims.py`. More figures are in [`figures/`](figures/).

</details>

## How to run

<!-- readme-commands -->
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu   # Linux, CPU only
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest
python -m waste_cls.cli run --config smoke --out runs/smoke
python scripts/pii_scan.py
python scripts/check_readme_claims.py
```

Full run on a GPU: [open the notebook in Google Colab](https://colab.research.google.com/github/maryam843/waste-image-classification/blob/main/notebooks/waste_classification.ipynb), choose a T4 runtime and run all cells.

## Repo structure

```text
src/waste_cls/       package: data, models, training, evaluation, Grad-CAM, plots, CLI
notebooks/           notebook (runs on Google Colab) and its executed copy
results/             results.json from the full run, plus its environment notes
figures/             learning curves, confusion matrices, Grad-CAM, error galleries, results bar chart
data_split/          committed train/validation/test split (hashes only)
hf_space/            Gradio app and setup notes for the Hugging Face Space
scripts/             README check, McNemar tests, personal data scan, Space build
tests/               pytest suite
docs/DECISIONS.md    design choices and reasons
.github/workflows/   CI (Ubuntu and Windows)
```

## Licence and credits

- Code: MIT licence, see [`LICENSE`](LICENSE).
- TrashNet dataset: Gary Thung and Mindy Yang, "Classification of Trash for Recyclability Status", 2016,
  [github.com/garythung/trashnet](https://github.com/garythung/trashnet), MIT licence. The images are not included;
  they keep their own licence.
- ResNet-18: He et al., "Deep Residual Learning for Image Recognition", 2016; ImageNet weights from torchvision.
- Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", 2017.
