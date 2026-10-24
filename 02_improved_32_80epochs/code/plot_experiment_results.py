import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "train_acc": "Training accuracy (%)",
    "val_acc": "Validation accuracy (%)",
    "train_loss": "Training loss",
    "val_loss": "Validation loss",
}
DISPLAY_NAMES = {
    "full": "Standard FFN",
    "no_ffn": "No-FFN",
    "identity": "Identity-FFN",
}


def read_history(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"epoch", *METRICS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")

        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} is empty")

    values = {
        key: np.asarray([float(row[key]) for row in rows], dtype=float)
        for key in required
    }
    if not all(np.isfinite(column).all() for column in values.values()):
        raise ValueError(f"{path} contains non-finite values")
    if not np.all(np.diff(values["epoch"]) > 0):
        raise ValueError(f"{path} epochs must be strictly increasing")
    return values


def read_result(path):
    result = {}
    if not path.exists():
        return result

    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            key, separator, value = line.strip().partition("=")
            if separator and key in {"best_val_acc", "test_acc"}:
                result[key] = float(value)
    return result


def display_name(group_name):
    if group_name in DISPLAY_NAMES:
        return DISPLAY_NAMES[group_name]
    if group_name.startswith("ffn_"):
        return f"FFN {group_name.removeprefix('ffn_')}"
    return group_name.replace("_", " ")


def load_runs(input_dir):
    grouped_runs = {}
    for history_path in sorted(input_dir.glob("*/history.csv")):
        run_name = history_path.parent.name
        match = re.match(r"^(.*)_seed\d+$", run_name)
        group_name = match.group(1) if match else run_name
        grouped_runs.setdefault(group_name, []).append(
            (read_history(history_path), read_result(history_path.with_name("result.txt")))
        )

    if not grouped_runs:
        raise FileNotFoundError(f"No */history.csv files found in {input_dir}")
    return grouped_runs


def plot_training_curves(grouped_runs, output_dir):
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for axis, (metric, ylabel) in zip(axes.flat, METRICS.items()):
        for index, (group_name, runs) in enumerate(grouped_runs.items()):
            max_epoch = max(len(history["epoch"]) for history, _ in runs)
            epochs = np.arange(1, max_epoch + 1)
            values = np.full((len(runs), max_epoch), np.nan)
            for run_index, (history, _) in enumerate(runs):
                metric_values = history[metric]
                values[run_index, :len(metric_values)] = metric_values

            counts = np.sum(np.isfinite(values), axis=0)
            mean = np.nanmean(values, axis=0)
            std = np.zeros(max_epoch)
            for epoch_index in range(max_epoch):
                epoch_values = values[:, epoch_index]
                epoch_values = epoch_values[np.isfinite(epoch_values)]
                if len(epoch_values) > 1:
                    std[epoch_index] = epoch_values.std(ddof=1)

            color = colors[index % len(colors)]
            label = display_name(group_name)
            axis.plot(epochs, mean, color=color, label=label)
            axis.fill_between(
                epochs,
                mean - std,
                mean + std,
                where=counts > 1,
                color=color,
                alpha=0.18,
            )

        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend()

    fig.suptitle("Training curves (mean ± SD across seeds)")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"training_curves.{extension}", dpi=220)
    plt.close(fig)


def plot_accuracy_comparison(grouped_runs, output_dir):
    labels = [display_name(name) for name in grouped_runs]
    best_values = []
    test_values = []

    for runs in grouped_runs.values():
        best_values.append([
            result.get("best_val_acc", float(np.max(history["val_acc"])))
            for history, result in runs
        ])
        test_values.append([
            result["test_acc"]
            for _, result in runs
            if "test_acc" in result
        ])

    has_test_values = any(test_values)
    metrics = [("Best validation accuracy", best_values)]
    if has_test_values:
        metrics.append(("Test accuracy", test_values))

    x = np.arange(len(labels))
    width = 0.8 / len(metrics)
    fig, axis = plt.subplots(figsize=(max(8, len(labels) * 2), 5))

    for index, (metric_name, values_by_group) in enumerate(metrics):
        means = [
            float(np.mean(values)) if values else np.nan
            for values in values_by_group
        ]
        stds = [
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            for values in values_by_group
        ]
        positions = x + (index - (len(metrics) - 1) / 2) * width
        bars = axis.bar(
            positions,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=metric_name,
            alpha=0.8,
        )
        for bar, mean in zip(bars, means):
            if np.isfinite(mean):
                axis.annotate(
                    f"{mean:.2f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )

    axis.set_xticks(x, labels, rotation=15, ha="right")
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Accuracy comparison (mean ± SD across seeds)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"accuracy_comparison.{extension}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot experiment training curves and accuracy from per-run CSV logs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results_cifar100_80"),
        help="Directory containing one subdirectory per run, each with history.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: figures_<input directory name>).",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    output_dir = args.output_dir or Path(f"figures_{args.input_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped_runs = load_runs(args.input_dir)
    plot_training_curves(grouped_runs, output_dir)
    plot_accuracy_comparison(grouped_runs, output_dir)

    print(f"Found {sum(map(len, grouped_runs.values()))} runs in {len(grouped_runs)} experiments.")
    print(f"Charts saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
