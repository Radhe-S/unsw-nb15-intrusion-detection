[README.md](https://github.com/user-attachments/files/35545965/README.md)
# Network Intrusion Detection with an MLP (UNSW-NB15)

Binary classification of network flows (normal vs attack) using a Multi-Layer Perceptron built in PyTorch. Mini project for Machine Learning-II (ANN / deep learning).

## Overview
- **Task:** classify each network flow as normal (0) or attack (1)
- **Model:** MLP, 186 inputs -> 128 -> 64 -> 32 -> 1 (ReLU hidden layers, sigmoid output via `BCEWithLogitsLoss`)
- **Optimizer:** Adam, learning rate 0.001, batch size 256, seed 42
- **Experiments:** learning rate, hidden layers/neurons, activation function, number of epochs
- **Baselines:** logistic regression and random forest (scikit-learn)

## Dataset
UNSW-NB15 (ISG group, UNSW Canberra; Moustafa and Slay), used through the cleaned, pre-split Kaggle version: https://www.kaggle.com/datasets/dhoogla/unswnb15 (license CC BY-NC-SA 4.0).

| File | Rows | Columns |
|---|---|---|
| `UNSW_NB15_training-set.parquet` | 175,341 | 36 |
| `UNSW_NB15_testing-set.parquet` | 82,332 | 36 |

Place both files in the `data/` folder. There are no missing values. Please cite the original UNSW-NB15 papers if you reuse the data.

## Preprocessing
1. Drop `label` (target) and `attack_cat` (would leak the answer) from the inputs
2. One-hot encode `proto`, `service`, `state` and align test columns to train (186 features)
3. Stratified 80/20 train/validation split of the training file
4. StandardScaler fitted on the training split only

## Results
Final model: (128, 64, 32), ReLU, lr=0.001, 50 epochs, weights from the epoch with the lowest validation loss.

| Model | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression | 0.7976 | 0.7421 | 0.9693 | 0.8406 |
| Random forest | 0.8647 | 0.8165 | 0.9729 | 0.8879 |
| MLP baseline (64, 32), 20 epochs | 0.8480 | 0.7984 | 0.9684 | 0.8752 |
| MLP final | 0.8409 | 0.7863 | 0.9762 | 0.8710 |

Validation F1 of the final model is 0.9589. The gap between validation and test scores appears for every model and points to a distribution shift between the training and testing partitions. Configurations were chosen on validation scores.

## Run it
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Open `project.ipynb`, select the `venv` kernel, then Restart and Run All. Full run takes roughly 40 minutes on CPU.

## Files
- `project.ipynb` - full pipeline: preprocessing, model, experiments, final evaluation
- `experiment_results.csv` - validation results of all parameter experiments
- `*.png` - training curves and confusion matrices
- `requirements.txt` - Python dependencies
