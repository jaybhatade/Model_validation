# Neural Network Model Validation Suite

A reproducible Python experiment comparing dropout, L2 weight decay, and early stopping on handwritten-digit classification. The suite records training and validation loss after every epoch, chooses settings using validation loss, and scores each finalist on a held-out test set.

## Results

With seed 42, dropout achieved the lowest validation loss. L2 achieved the lowest test loss. Both matched the baseline on test accuracy.

| Model | Selected setting | Validation loss ↓ | Test loss ↓ | Test accuracy ↑ |
| --- | --- | ---: | ---: | ---: |
| Baseline | 100 epochs | 0.1464 | 0.1015 | 96.94% |
| Dropout | 50% dropout | **0.1177** | 0.1534 | 96.94% |
| L2 weight decay | Strength 0.001 | 0.1282 | **0.0978** | 96.94% |
| Early stopping | Epoch 39 of 49 | 0.1437 | 0.1125 | 96.39% |

![Training and validation cross-entropy across epochs](model_validation/results/learning_curves.svg)

The baseline showed mild overfitting after epoch 39. Its training loss continued to fall while its validation loss rose from 0.1437 to 0.1464. These results describe one stratified split. [Full report](model_validation/results/report.md) · [Per-epoch data](model_validation/results/learning_curves.csv)

## Quick start

From the repository root, use Python 3.12 in an activated virtual environment.

```sh
python -m pip install -r model_validation/requirements.txt
python -m model_validation
```

The default run uses scikit-learn’s bundled digits dataset and writes a Markdown report, PNG figure, and CSV history to `model_validation/results/`.

## Run on your data

Supply a UTF-8 CSV with a header, finite numeric features, and one class-label column. Each class needs enough examples for all three splits.

```sh
python -m model_validation --csv dataset.csv --target label --output results/custom
```

Use `--epochs`, `--patience`, and `--seed` to change the defaults of 100, 10, and 42.

## Experiment design

1. Stratify the data into 60% training, 20% validation, and 20% test rows. Fit the feature scaler on the training split.
2. Train a 128-unit ReLU network using the same initialization and batch order for every variant.
3. Compare three dropout rates and three L2 strengths at the same epoch budget. Early stopping restores the checkpoint with the lowest observed validation loss.
4. Evaluate the four finalists using test cross-entropy, accuracy, and macro F1. Compute learning curves with dropout disabled and the L2 penalty excluded so the losses are comparable.

## Source guide

| Module | Responsibility |
| --- | --- |
| [data.py](model_validation/data.py) | Load and validate data, split rows, and scale features |
| [training.py](model_validation/training.py) | Train the network and track checkpoints |
| [__main__.py](model_validation/__main__.py) | Run experiments, select settings, and evaluate finalists |
| [report.py](model_validation/report.py) | Generate learning curves, CSV histories, and the report |
