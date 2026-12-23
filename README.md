<img src="/lesnet/static/logo.png" align="right" width="100" height="100" />

# LesNet  ![View SkinVestigatorAI on GitHub](https://img.shields.io/github/stars/Thomasbehan/LesNet?color=232323&label=LesNet&logo=github&labelColor=232323)
![Sensitivity](https://img.shields.io/badge/Sensitivity-97.0%25-darkgreen)
![Specificity](https://img.shields.io/badge/Specificity-43.8%25-orange)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.835-darkgreen)
![ECE](https://img.shields.io/badge/ECE-0.068-blue)
![GitHub license](https://img.shields.io/github/license/Thomasbehan/LesNet) [![Actions Status](https://github.com/Thomasbehan/LesNet/workflows/Automated%20Testing/badge.svg)](https://github.com/Thomasbehan/LesNet/actions)
[![Actions Status](https://github.com/Thomasbehan/LesNet/workflows/CodeQL/badge.svg)](https://github.com/Thomasbehan/LesNet/actions)

> LesNet is an open-source project for deep learning-based skin cancer detection. It aims to create a reliable tool and foster community involvement in critical AI problems. The repository includes code for data preprocessing, model building, and performance evaluation. Contribute and shape the future of skin cancer detection.

[![Demo](https://img.shields.io/badge/-Live_Demo-black?style=for-the-badge&logo=render)](https://lesnet.onrender.com/) 

<sub><i>The demo sleeps when nobody is using it, so the first visit after a quiet spell can take a few moments to wake it.</i></sub>

## Table of Contents
- [Getting Started](#getting-started)
- [Data](#data)
- [Model](#model)
- [Performance](#performance)
- [The App](#the-app)
- [JEPA World Model](#jepa-world-model)
- [Contributing](#contributing)
- [License](#license)
- [References](#references)
- [Citation](#citation)
- [Disclaimer](#disclaimer)
 
# Getting Started
<img src="screenshot.png" align="center" />

These instructions will help you set up the project on your local machine for development and testing purposes. See [deployment](#deployment) for notes on deploying the project on a live system.

## Quick Setup for Development

To quickly set up LesNet for development, follow these steps
(Requires Python >=3.11,<3.13):

1. **Upgrade Your Packaging Tools:**
   Ensure your `pip` and `setuptools` are up-to-date by running:
   ```bash
   python -m pip install --upgrade pip setuptools
   ```

2. **Install LesNet:**
   In the project directory, install the project in editable mode with:
   ```bash
   python -m pip install -e .[testing]
   ```

3. **Run the Application:**
   Start the application with auto-reloading using:
   ```bash
   pserve development.ini --reload
   ```
   Then open http://localhost:6543. The model is fetched on first use.

To run it the way the live demo does, which starts much faster:
```bash
python -m commands.build_site --out www
python -m lesnet.serve www
```

## Running the Tests and Linting
[![Actions Status](https://github.com/Thomasbehan/LesNet/workflows/Automated%20Testing/badge.svg)](https://github.com/Thomasbehan/LesNet/actions)
[![Actions Status](https://github.com/Thomasbehan/LesNet/workflows/CodeQL/badge.svg)](https://github.com/Thomasbehan/LesNet/actions)

### Running the Tests
To run the tests, run the following command:
```bash
python -m pytest
```

### Running the Linter
To run the linter, run the following command:
```bash
python -m ruff check
```

## Model Downloader

To download and prepare a specific model for use, you can use the `download_model.py` script located in the `commands` directory. This script accepts the model identifier as an argument.

### Usage

Run the following command from the root of the project directory:

```bash
python .\commands\download_model.py -m <model_id>
```

### Available Models

LesNet 4.1 is a **calibrated, abstaining triage system** (benign / suspicious / malignant) with
an auxiliary fine-grained lesion classifier — not a plain top-N classifier. See
[`docs/model-redesign.md`](docs/model-redesign.md) for the full design.

| Model | Tier | Trained on | Input | Notes |
|-------|------|-----------|-------|-------|
| **M-4s** | Released ✅ | 40k-image ISIC sample | 224px | Released EfficientNetV2-S triage model. The live demo uses [LesNet's own network](docs/own-model.md). |
| **M-4** | Planned 🏆 | Full ISIC archive (531,667 images) | — | Full-data model — training scheduled, not yet released. |
| M-0003 / M-0015 / M-0015s / M-0031 | Legacy 💾 | — | — | Deprecated single-label classifiers. |

#### Example
```bash
python commands/download_model.py -m M-4s
```

## Data
Images are sourced from the [ISIC Archive](https://www.isic-archive.com) via the resumable
`commands/download_isic_archive.py` downloader. The full archive (**531,667 labelled images across
44 diagnoses**, real prevalence ~94% benign / ~5% malignant) is split 416k train / 56k val /
59k test with patient/lesion-grouped, leakage-free splits. The released **M-4s** model is
trained on a 40k sample of it; the full-data **M-4** is planned next.

### Data Source
The dataset used for training the model is sourced from the International Skin Imaging Collaboration (ISIC) Archive. The ISIC Archive is a large-scale resource for skin image analysis, providing open access to a wide variety of images for the development and evaluation of automated diagnostic systems.

For more information about the ISIC Archive and to access the data, visit [ISIC Archive](https://www.isic-archive.com).

### Data Organization
The images are organized into three folders:

1. `data/train`: Contains all images, which are used for training the model.
2. Images are placed in folders with their label as its name, for example `data/train/melanoma`

## Model
An EfficientNetV2-S backbone fuses image features with patient metadata (age/sex/site) into a
primary 3-way **triage** head (benign / suspicious / malignant) plus an auxiliary fine-grained
diagnosis head. Outputs are temperature-calibrated, gated by an out-of-distribution / image-quality
check, and wrapped with conformal prediction; the decision threshold is chosen **sensitivity-first**
(catch malignancies), and uncertain inputs **abstain** ("inconclusive — see a clinician"). See
[`docs/model-redesign.md`](docs/model-redesign.md).

## Performance

Held-out test metrics (malignant-vs-rest, sensitivity-first operating point):

| Model | Sensitivity | Specificity | ROC-AUC | PR-AUC | ECE | Conformal cov. |
|-------|------------|-------------|---------|--------|-----|----------------|
| **M-4s** (40k) | 0.970 | 0.438 | 0.835 | 0.606 | 0.068 | 0.895 |

> Sensitivity-first means high malignant recall is prioritised over specificity; at low real-world
> prevalence the positive predictive value is modest by design, and the system abstains when unsure.
> **Research/triage use only — not a diagnosis.**


### Model 3 Targets

| Metric            | Target Range  | Progress                                                                       |
|-------------------|---------------|--------------------------------------------------------------------------------|
| **Loss**          | Close to 0    | ![Progress](https://progress-bar.dev/51/?scale=0..100&title=progress&suffix=)  |
| **Accuracy**      | 85% - 95%     | ![Progress](https://progress-bar.dev/90/?scale=85..95&title=progress&suffix=)  |
| **Precision**     | 80% - 90%     | ![Progress](https://progress-bar.dev/100/?scale=80..90&title=progress&suffix=) |
| **Recall**        | 85% - 95%     | ![Progress](https://progress-bar.dev/92/?scale=85..95&title=progress&suffix=)  |

## The App

Scan a spot with a phone or computer, get advice on how soon to have it seen, look at it in 3D, and track it over time.
A small square around the spot is scored by the server and dropped; it is never saved. Tracked spots stay in your own
browser. It speaks English, German, Spanish, French, Italian and Portuguese; the translations were made by computer and no
doctor has checked them.

There is also an [Android app](docs/app.md#the-android-app) with the same screens. It scores the photo on the phone, works
with no connection, and has no permission to use the internet. Download the APK from the
[releases page](https://github.com/Thomasbehan/LesNet/releases). It is a test build: it has never run on a real phone.

It runs [LesNet's own network](docs/own-model.md), trained on 62,560 openly licensed photos. On 3,835 clinic photos from a
team it never learned from it flagged 98% of skin cancers and **88% of melanomas**, so a calm result is not an all-clear. It
is cautious: it also flags 7 in 10 harmless spots. [`docs/app.md`](docs/app.md) has the full figures, exactly what is sent,
and how it is built.

## JEPA World Model

A **deployable skin-lesion triage family** built on [DINOv2](https://github.com/facebookresearch/dinov2)
(Apache-2.0, commercial use permitted) with calibrated abstaining heads, an out-of-distribution
gate, and a measured 512 MB inference budget. Standalone PyTorch subsystem in
[`lesnet/jepa/`](lesnet/jepa/) (`pip install -e ".[jepa]"`).

Held-out test split, measured **through the served ONNX artifact** — not an in-memory probe:

| Variant | Backbone | Params | Sens | Spec | ROC-AUC | pAUC@80%TPR | dx top-3 | OOD rej. | RSS | Fits 512 MB |
|---------|----------|--------|------|------|---------|-------------|----------|----------|-----|-------------|
| **Small v5.1** ⭐ | DINOv2 ViT-S/14 | 21.5M | 0.925 | **0.943** | **0.974** | **0.181** | **0.855** | 1.00 | **165 MB** | ✅ |
| Medium | DINOv2 ViT-B/14 | 85.5M | 0.929 | 0.910 | 0.963 | 0.173 | 0.853 | 1.00 | 435 MB | ✅ |
| Large | DINOv2 ViT-L/14 | 303M | 0.908 | 0.864 | 0.951 | 0.166 | 0.826 | 1.00 | 1.3 GB | ❌ research only |

**Small powered the `/predict` API and the app until 5.2**; since 5.3 both use [LesNet's own network](docs/own-model.md),
and setting `LESNET_JEPA_VARIANT` brings this one back for `/predict` (v5.1: measured on the full 5,913-image test split; Medium/Large rows are
the v5.0.0 n=400 figures). It beats Large on every clinical metric at 1/14 the size — quality scales
*inversely* with capacity here because the heads are linear probes on frozen features — and peaks at
~200 MB on a 12 MP phone photo, where Medium sat too close to the demo's 512 MB limit. See
[`docs/jepa-evaluation.md`](docs/jepa-evaluation.md) and the ten-encoder comparison in
[`docs/backbone-bakeoff.md`](docs/backbone-bakeoff.md).

Against the previous release, Small improves specificity **0.746 → 0.905**, diagnosis top-3
**0.543 → 0.852**, and OOD rejection **0.93 → 1.00**, while being 14x smaller — because the encoder
is *inherited* rather than trained from scratch on 553k images.
[`docs/architecture-research-2026.md`](docs/architecture-research-2026.md) explains the reasoning,
including which stronger dermatology models had to be refused on licence grounds.

> ⚠️ These figures are on a **class-balanced** split (~50% malignant). The real archive is ~0.4–5%
> malignant, so they are **not** comparable to prospective clinical studies and PPV at true
> prevalence will be far lower. Research/triage only — **not a diagnosis**.

```bash
# fetch a release asset, then serve it
tar xzf lesnet-jepa-small.tar.gz
LESNET_JEPA_ARTIFACTS=$PWD/small pserve development.ini

# rebuild the family from scratch (downloads DINOv2, fits heads, evaluates)
python commands/build_jepa_family.py --out artifacts/family --manifest data/isic_dx/manifest.csv

# live training dashboard (no TensorBoard needed)
python commands/train_dashboard.py --artifacts artifacts/family/small
```

## Contributing
contributions to LesNet are welcome! For guidelines on contributing, and learning how to contribute, please read [CONTRIBUTING.md](CONTRIBUTING.md). By participating in this project, you agree to abide by its terms.

## License
LesNet is released under the Mozilla Public License 2.0 (MPL 2.0). For more details, see the [LICENSE](License) file.

## Acknowledgments
Gratitude to the International Skin Imaging Collaboration (ISIC) for providing access to their extensive archive of skin lesion images, which has been instrumental in the development and refinement of this model.

## References
- International Skin Imaging Collaboration (ISIC). The ISIC Archive. https://www.isic-archive.com

## Citation
For academic and research use, please cite this work as follows:

"LesNet: A Deep Learning-Based Skin Cancer Detection Tool, available at: https://github.com/Thomasbehan/LesNet", 2024.

## Disclaimer
LesNet is not intended for clinical diagnosis or medical use. It is a research tool aimed at fostering developments in the field of automated skin lesion analysis. Always consult a qualified healthcare provider for medical advice and diagnosis.

