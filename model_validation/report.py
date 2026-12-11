"""Export the full learning histories, model comparison plot, and report."""

import csv


def write_results(output, dataset, sizes, classes, seed, trials, selected, winner, metrics):
    output.mkdir(parents=True, exist_ok=True)
    selected_settings = {(trial.name, trial.setting) for trial in selected}
    with (output / "learning_curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "setting", "selected", "epoch", "checkpoint",
                         "train_loss", "validation_loss"])
        for trial in trials:
            for epoch in trial.run.history:
                writer.writerow([trial.name, trial.setting,
                                 (trial.name, trial.setting) in selected_settings,
                                 epoch.number, epoch == trial.run.checkpoint,
                                 epoch.train_loss, epoch.validation_loss])

    plot_curves(output / "learning_curves.png", selected)
    (output / "report.md").write_text(
        build_report(dataset, sizes, classes, seed, trials, selected, winner, metrics),
        encoding="utf-8",
    )


def plot_curves(path, selected):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    styles = (("#344054", "-"), ("#087F8C", "--"), ("#99501E", "-."), ("#6941C6", ":"))
    for axis, field, title in zip(axes, ("train_loss", "validation_loss"), ("Training", "Validation")):
        for trial, (color, style) in zip(selected, styles):
            history = trial.run.history
            axis.plot([epoch.number for epoch in history], [getattr(epoch, field) for epoch in history],
                      color=color, linestyle=style, linewidth=1.7, label=trial.name)
            checkpoint = trial.run.checkpoint
            axis.scatter(checkpoint.number, getattr(checkpoint, field), color=color, marker="D", s=20)
        axis.set(title=title, xlabel="Epoch", yscale="log")
        axis.grid(True, alpha=0.22)
    axes[0].set_ylabel("Cross-entropy (log scale)")
    axes[1].legend(frameon=False)
    figure.suptitle("Learning curves by regularization method\nDiamonds mark evaluated checkpoints")
    figure.savefig(path, dpi=160)


def build_report(dataset, sizes, classes, seed, trials, selected, winner, metrics):
    train_size, validation_size, test_size = sizes
    lines = [
        "# Model validation report", "",
        f"Dataset **{dataset}** with {classes} classes and a stratified 60/20/20 split "
        f"of {train_size:,} training, {validation_size:,} validation, and {test_size:,} test rows. "
        f"The random seed was {seed}. Feature scaling was fitted on the training split.", "",
        "All variants used the same 128-unit ReLU network, initialization, and batch order. "
        "Dropout and L2 settings were selected by final validation cross-entropy at the common epoch budget. "
        "Early stopping restored its lowest-validation-loss checkpoint. "
        "All losses below use evaluation mode and exclude the L2 penalty. The test set was held back "
        "until all settings and the validation winner were chosen.", "",
        "## Held-out results", "",
        "| Model | Setting | Epochs run | Evaluated epoch | Train loss | Validation loss | Test loss | Test accuracy | Test macro F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for trial in selected:
        epoch = trial.run.checkpoint
        test = metrics[trial.name]
        lines.append(f"| {trial.name} | {trial.setting} | {len(trial.run.history)} | {epoch.number} | "
                     f"{epoch.train_loss:.4f} | {epoch.validation_loss:.4f} | {test['loss']:.4f} | "
                     f"{test['accuracy']:.2%} | {test['macro_f1']:.4f} |")

    baseline = selected[0].run
    best = min(baseline.history, key=lambda epoch: epoch.validation_loss)
    last = baseline.checkpoint
    diagnosis = ("Training loss fell while validation loss rose over that interval, which indicates overfitting."
                 if last.train_loss < best.train_loss and last.validation_loss > best.validation_loss
                 else "The curves showed no clear late-stage divergence under this epoch budget.")
    winner_test = metrics[winner.name]
    lowest_test_loss = min(metrics, key=lambda name: metrics[name]["loss"])
    lines += [
        "", "## Findings", "",
        f"Baseline validation loss reached its minimum of {best.validation_loss:.4f} at epoch {best.number} "
        f"and ended at {last.validation_loss:.4f} at epoch {last.number}. Over that interval, "
        f"training loss went from {best.train_loss:.4f} to {last.train_loss:.4f}. {diagnosis}", "",
        f"**{winner.name}** had the lowest validation loss ({winner.run.checkpoint.validation_loss:.4f}). "
        f"It reached {winner_test['accuracy']:.2%} test accuracy and {winner_test['loss']:.4f} test loss. "
        f"The baseline reached {metrics['Baseline']['accuracy']:.2%} accuracy and "
        f"{metrics['Baseline']['loss']:.4f} loss. {lowest_test_loss} recorded the lowest test "
        f"loss ({metrics[lowest_test_loss]['loss']:.4f}) among the four variants. "
        "These estimates come from a single split.", "",
        "## Validation tuning results", "",
        "| Method | Candidate | Final validation loss |", "| --- | --- | ---: |",
    ]
    for trial in trials:
        if trial.name in ("Dropout", "L2 weight decay"):
            lines.append(f"| {trial.name} | {trial.setting} | {trial.run.checkpoint.validation_loss:.4f} |")

    lines += ["", "![Training and validation loss by regularization method](learning_curves.png)", "",
              "[Per-epoch loss data for all trials](learning_curves.csv)", ""]
    return "\n".join(lines)
