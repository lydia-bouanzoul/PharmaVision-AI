# PharmaVision AI
Visual recognition and anomaly detection of pharmaceutical tablets (Pattern Recognition project, UMBB, M2 I2A).

## Run
1. Open `PharmaVision_Pattern_Recognition_Project_v2.ipynb` in Google Colab (GPU recommended), Run all.
2. Dataset is downloaded automatically from Kaggle ([`tahirlee/pharmaceutical-tablets-dataset`](https://www.kaggle.com/datasets/tahirlee/pharmaceutical-tablets-dataset)).
3. Outputs (results CSV, embeddings, selected model) go to `outputs/`.

## Pipeline
data checks -> classical descriptors + SVM -> pretrained/self-supervised embeddings + autoencoder + fine-tuning -> ensembles (bagging/OOB, boosting, stacking) -> CBIR -> nested-CV evaluation, bootstrap CI, McNemar -> error analysis -> demo.

## Reproducibility
Seed = 42.

Official train/val/test split is fixed; tuning uses train+val only; test is evaluated once per model.

Config: {"seed": 42, "img_size": 224, "cv_folds": 5, "inner_cv_folds": 3, "ae_latent": 128, "ae_epochs": 60, "ae_lr": 0.001, "ft_epochs": 20, "ft_lr": 0.0003, "ft_batch": 16, "bootstrap": 1000, "tsne_perplexity": 30}

## Team
| Member | Role |
|---|---|
| BOUANZOUL Lydia | data & integrity checks |
| CHAREF Wissam | classical baseline |
| TARCHOUNE Aicha | representations (AE / ResNet / DINO) |
| TAKHERROUBT Manel | ensembles |
| MERDAS Manel | CBIR + demo |
| KHARCHOUCHE Mohamed Wassim | evaluation & report |
