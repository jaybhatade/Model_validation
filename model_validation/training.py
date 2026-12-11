"""Train a one-hidden-layer classifier with mini-batch momentum SGD."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax


@dataclass(frozen=True)
class Epoch:
    number: int
    train_loss: float
    validation_loss: float


@dataclass
class Run:
    model: "Network"
    history: list[Epoch]
    checkpoint: Epoch


class Network:
    def __init__(self, input_size, classes, seed, hidden_size=128):
        rng = np.random.default_rng(seed)
        self.parameters = [
            rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size)),
            np.zeros(hidden_size),
            rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, classes)),
            np.zeros(classes),
        ]
        self.velocity = [np.zeros_like(parameter) for parameter in self.parameters]

    def predict_log_proba(self, features):
        weights_in, bias_in, weights_out, bias_out = self.parameters
        hidden = np.maximum(features @ weights_in + bias_in, 0)
        return log_softmax(hidden @ weights_out + bias_out, axis=1)

    def train_batch(self, features, labels, dropout, l2, rng):
        weights_in, bias_in, weights_out, bias_out = self.parameters
        hidden = np.maximum(features @ weights_in + bias_in, 0)
        # Inverted dropout keeps the expected activations the same at evaluation.
        mask = (rng.random(hidden.shape) >= dropout) / (1 - dropout) if dropout else 1
        activations = hidden * mask
        gradient = np.exp(log_softmax(activations @ weights_out + bias_out, axis=1))
        gradient[np.arange(len(labels)), labels] -= 1
        gradient /= len(labels)
        hidden_gradient = (gradient @ weights_out.T) * (hidden > 0) * mask
        # The penalty is (l2 / 2) * sum(weights ** 2). Biases are excluded.
        gradients = (
            features.T @ hidden_gradient + l2 * weights_in,
            hidden_gradient.sum(axis=0),
            activations.T @ gradient + l2 * weights_out,
            gradient.sum(axis=0),
        )
        for parameter, velocity, derivative in zip(self.parameters, self.velocity, gradients):
            velocity *= 0.9
            velocity -= 0.015 * derivative
            parameter += velocity


def cross_entropy(log_proba, labels):
    return float(-log_proba[np.arange(len(labels)), labels].mean())


def train(train_set, validation_set, classes, epochs, seed, *, dropout=0, l2=0, patience=0):
    features, labels = train_set
    model = Network(features.shape[1], classes, seed)
    shuffle_rng, dropout_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    history = []
    best_epoch = None
    best_weights = None

    for number in range(1, epochs + 1):
        order = shuffle_rng.permutation(len(labels))
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            model.train_batch(features[batch], labels[batch], dropout, l2, dropout_rng)

        epoch = Epoch(number, cross_entropy(model.predict_log_proba(features), labels),
                      cross_entropy(model.predict_log_proba(validation_set[0]), validation_set[1]))
        if not np.isfinite([epoch.train_loss, epoch.validation_loss]).all():
            raise ValueError(f"Training produced a non-finite loss at epoch {number}.")
        history.append(epoch)

        if patience:
            if best_epoch is None or epoch.validation_loss < best_epoch.validation_loss:
                best_epoch = epoch
                best_weights = [parameter.copy() for parameter in model.parameters]
            if number - best_epoch.number >= patience:
                break

    if best_epoch is not None:
        model.parameters = best_weights
    return Run(model, history, best_epoch or history[-1])
