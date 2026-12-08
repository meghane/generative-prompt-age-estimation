
# Generative Prompt Age Estimation

**Meghan Thomas | Florida Atlantic University**

**Best Kaggle RMSE: 5.29**

## Overview

The goal of this competition is to predict the age specified
in the prompt used to generate an AI-generated facial portrait.

My approach combines pretrained neural networks, statistical
image features, and multiple regression models. The final
predictions are generated using a weighted ensemble optimized
through cross-validation.

## Dataset

The dataset contains 520 AI-generated facial portraits.

| Dataset | Images |
|---------|-------:|
| Training | 424 |
| Validation | 48 |
| Testing | 48 |
| Total | 520 |

Training ages range from 4 to 103 years. The final submission
contains predictions for 96 unlabeled images.

Performance is evaluated using Root Mean Squared Error (RMSE).

**RMSE = √[(1/n) Σ(yᵢ − ŷᵢ)²]**

Lower RMSE indicates better prediction accuracy.

## Methodology

### Feature Extraction

Given the small training dataset, I used pretrained models
as feature extractors rather than training a neural network
from scratch.

| Model | Purpose |
|-------|---------|
| DINOv2 Base | General visual features |
| DINOv2 Large | Higher-dimensional visual features |
| ViT Age Classifier | Age-specific facial features |
| ResNet50 | Convolutional image features |
| EfficientNet-B0 | Complementary image features |

Features are extracted from both the original and horizontally
flipped images and averaged. Handcrafted statistical features
are also included in selected model configurations.

### Regression and Model Selection

I experimented with several regression algorithms:

- Support Vector Regression (SVR)
- Kernel Ridge Regression (KRR)
- Ridge Regression
- LightGBM

Different combinations of extracted features, hyperparameters,
and PCA dimensions were evaluated to determine which
configurations performed best.

Five-fold stratified cross-validation was used with a random
seed of 42. Age quantiles were used for stratification to
maintain a representative age distribution across folds.

### Ensemble

Candidate models were ranked by their out-of-fold RMSE.
The selected models were combined using a weighted ensemble,
with weights optimized using SciPy's SLSQP algorithm.

The weights are non-negative and sum to one.


## Results

Throughout the competition, I experimented with different
feature extractors, regression algorithms, hyperparameters,
and ensemble configurations.

My first submission achieved an RMSE of 10.73. After several
iterations, incorporating pretrained visual embeddings and
multiple regression models improved the score to 6.44.

The final approach introduced DINOv2 Large, age-specific
transformer features, additional regression configurations,
and optimized ensemble weights.

| Submission | Kaggle RMSE |
|------------|------------:|
| Initial Submission | 10.73 |
| Intermediate Submission | 6.44 |
| Final Submission | 5.29 |

The final solution achieved a **50.70% reduction in RMSE**
compared to the initial submission.

Selected results from intermediate experiments:

| Model | Validation RMSE |
|-------|----------------:|
| DINOv2 + PCA + SVR | 5.8424 |
| DINOv2 + SVR | 5.9968 |
| DINOv2 + LightGBM | 6.3305 |
| Combined Features + LightGBM | 6.3503 |
| Intermediate Ensemble | 5.6487 |


## Repository Structure

```text
generative-prompt-age-estimation/
├── data/
│   ├── images/
│   │   ├── training/
│   │   ├── validation/
│   │   └── test/
│   ├── training.csv
│   ├── test.csv
│   └── sample-solution.csv
├── src/
│   └── age_prediction_v2.py
├── outputs/
├── submissions/
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset and generated feature caches are excluded from
the repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/meghane/generative-prompt-age-estimation.git
cd generative-prompt-age-estimation
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the original competition dataset and place the
files in the `data/` directory as shown above.

For GPU acceleration, install the appropriate CUDA-enabled
version of PyTorch from https://pytorch.org/.

## Running the Program

From the root directory, run:

```bash
python src/age_prediction_v2.py
```

The program automatically extracts features, evaluates
regression models, optimizes ensemble weights, and generates
the final submission.

Pretrained model weights are downloaded during the first run.
Extracted features are cached to speed up subsequent runs.

The final submission is saved to:

```text
submissions/submission_age_v2.csv
```

Model scores, validation predictions, and ensemble weights
are saved in the `outputs/` directory.

## Reproducibility

The original experiments were conducted using:

- Windows
- Python 3.13
- NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)
- CUDA-enabled PyTorch
- Random seed: 42
- Five-fold stratified cross-validation

All feature extraction, model configurations, hyperparameters,
and ensemble optimization are included in the final Python
script.

Results may vary slightly depending on hardware, dependency
versions, and pretrained model revisions.

## Limitations

The small training dataset increases the risk of overfitting.
Additionally, the pretrained age classifier estimates apparent
facial age, which may differ from the age specified in a
generative prompt.

Ensemble weights are optimized using out-of-fold predictions,
so the resulting validation score may be optimistic.


## Use of AI

ChatGPT was used throughout this project to assist with
code development, debugging, and troubleshooting. I
encountered numerous roadblocks during implementation,
particularly with model integration, feature extraction,
and improving prediction accuracy.

AI assistance helped me explore alternative approaches,
resolve technical issues, and refine the implementation.
I tested the suggested approaches, evaluated their
performance, and made adjustments based on the validation
results and Kaggle leaderboard scores.

The final solution was developed through an iterative
process of experimentation, troubleshooting, and evaluation.


## References

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [ViT Age Classifier](https://huggingface.co/nateraw/vit-age-classifier)
- [ResNet](https://arxiv.org/abs/1512.03385)
- [EfficientNet](https://arxiv.org/abs/1905.11946)
- [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)
- [Scikit-learn](https://scikit-learn.org/)
- [LightGBM](https://lightgbm.readthedocs.io/)
