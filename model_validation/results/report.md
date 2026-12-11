# Model validation report

Dataset **scikit-learn handwritten digits** with 10 classes and a stratified 60/20/20 split of 1,078 training, 359 validation, and 360 test rows. The random seed was 42. Feature scaling was fitted on the training split.

All variants used the same 128-unit ReLU network, initialization, and batch order. Dropout and L2 settings were selected by final validation cross-entropy at the common epoch budget. Early stopping restored its lowest-validation-loss checkpoint. All losses below use evaluation mode and exclude the L2 penalty. The test set was held back until all settings and the validation winner were chosen.

## Held-out results

| Model | Setting | Epochs run | Evaluated epoch | Train loss | Validation loss | Test loss | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | fixed budget | 100 | 100 | 0.0038 | 0.1464 | 0.1015 | 96.94% | 0.9693 |
| Dropout | dropout=0.5 | 100 | 100 | 0.0022 | 0.1177 | 0.1534 | 96.94% | 0.9694 |
| L2 weight decay | l2=0.001 | 100 | 100 | 0.0092 | 0.1282 | 0.0978 | 96.94% | 0.9693 |
| Early stopping | patience=10 | 49 | 39 | 0.0130 | 0.1437 | 0.1125 | 96.39% | 0.9637 |

## Findings

Baseline validation loss reached its minimum of 0.1437 at epoch 39 and ended at 0.1464 at epoch 100. Over that interval, training loss went from 0.0130 to 0.0038. Training loss fell while validation loss rose over that interval, which indicates overfitting.

**Dropout** had the lowest validation loss (0.1177). It reached 96.94% test accuracy and 0.1534 test loss. The baseline reached 96.94% accuracy and 0.1015 loss. L2 weight decay recorded the lowest test loss (0.0978) among the four variants. These estimates come from a single split.

## Validation tuning results

| Method | Candidate | Final validation loss |
| --- | --- | ---: |
| Dropout | dropout=0.1 | 0.1310 |
| Dropout | dropout=0.25 | 0.1196 |
| Dropout | dropout=0.5 | 0.1177 |
| L2 weight decay | l2=0.0001 | 0.1439 |
| L2 weight decay | l2=0.001 | 0.1282 |
| L2 weight decay | l2=0.01 | 0.1371 |

![Training and validation loss by regularization method](learning_curves.svg)

[Per-epoch loss data for all trials](learning_curves.csv)
