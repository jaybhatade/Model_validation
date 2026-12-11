"""Run the same training and evaluation protocol for every model variant."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from .data import load_splits
from .report import write_results
from .training import Run, cross_entropy, train


@dataclass
class Trial:
    name: str
    setting: str
    run: Run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Labeled CSV. Defaults to bundled digits data.")
    parser.add_argument("--target", default="target", help="CSV label column (default: target).")
    parser.add_argument("--output", type=Path, default=Path("model_validation/results"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1 or not 0 <= args.seed < 2**32:
        parser.error("epochs and patience must be positive, and seed must be between 0 and 2^32 - 1")

    try:
        run_experiments(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


def run_experiments(args):
    train_set, validation_set, test_set, classes = load_splits(args.csv, args.target, args.seed)

    def fit(name, **options):
        setting = ", ".join(f"{key}={value:g}" for key, value in options.items()) or "fixed budget"
        print(f"Training {name} ({setting})", flush=True)
        run = train(train_set, validation_set, classes, args.epochs, args.seed, **options)
        return Trial(name, setting, run)

    # A single BLAS thread avoids parallel overhead for these small matrix operations.
    with threadpool_limits(limits=1, user_api="blas"):
        baseline = fit("Baseline")
        dropout = [fit("Dropout", dropout=rate) for rate in (0.10, 0.25, 0.50)]
        l2 = [fit("L2 weight decay", l2=strength) for strength in (0.0001, 0.001, 0.01)]
        early = fit("Early stopping", patience=args.patience)

        def validation_loss(trial):
            return trial.run.checkpoint.validation_loss

        selected = [baseline, min(dropout, key=validation_loss), min(l2, key=validation_loss), early]
        winner = min(selected, key=validation_loss)
        test_features, test_labels = test_set
        metrics = {}
        for trial in selected:
            log_proba = trial.run.model.predict_log_proba(test_features)
            predictions = log_proba.argmax(axis=1)
            metrics[trial.name] = {
                "loss": cross_entropy(log_proba, test_labels),
                "accuracy": accuracy_score(test_labels, predictions),
                "macro_f1": f1_score(test_labels, predictions, average="macro", zero_division=0),
            }

    dataset = args.csv.name if args.csv else "scikit-learn handwritten digits"
    sizes = (len(train_set[1]), len(validation_set[1]), len(test_labels))
    write_results(args.output, dataset, sizes, classes, args.seed,
                  [baseline, *dropout, *l2, early], selected, winner, metrics)
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
