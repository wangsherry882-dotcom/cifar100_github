"""Visualize CIFAR-100 experiment 2. Requires numpy and matplotlib.

Usage: python plot_cifar100_exp2.py [--input-dir DIR] [--output-dir DIR]
Error bars and shaded bands show sample SD across available seeds.
"""

import argparse
import csv
import re
from pathlib import Path

from plot_experiment_results import (
    METRICS, display_name, np, plt, read_history, plot_accuracy_comparison,
)


SUMMARY_METRICS = {
    "best_val_acc": ("Best validation accuracy", "%", 1),
    "test_acc": ("Test accuracy", "%", 1),
    "test_loss": ("Test loss", "loss", 1),
    "trainable_params": ("Trainable parameters", "million", 1e6),
    "total_params": ("Total parameters", "million", 1e6),
    "training_time_sec": ("Training time", "minutes", 60),
    "peak_memory_mb": ("Peak GPU memory", "MiB", 1),
    "best_epoch": ("Best epoch", "epoch", 1),
}


def load_experiments(directory):
    groups = {}
    for path in directory.glob("*/history.csv"):
        match = re.fullmatch(r"(.*)_seed(\d+)", path.parent.name)
        name, seed = (match[1], int(match[2])) if match else (path.parent.name, 0)
        result = {}
        result_path = path.with_name("result.txt")
        if result_path.exists():
            for line in result_path.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip() in SUMMARY_METRICS:
                    number = float(value.strip())
                    if not np.isfinite(number):
                        raise ValueError(f"Non-finite {key} in {result_path}")
                    result[key.strip()] = number
        history = read_history(path)
        result.setdefault("best_val_acc", float(history["val_acc"].max()))
        result.setdefault("best_epoch", float(history["epoch"][history["val_acc"].argmax()]))
        groups.setdefault(name, []).append((seed, history, result))
    if not groups:
        raise ValueError(f"No */history.csv files found in {directory}")

    def order(name):
        match = re.fullmatch(r"ffn_(\d+)", name)
        return (0, int(match[1])) if match else (1, name)

    return {
        name: [(history, result) for _, history, result in sorted(groups[name], key=lambda r: r[0])]
        for name in sorted(groups, key=order)
    }


def save_figure(fig, directory, name):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def stats(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def plot_curves(groups, directory):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        for index, (name, runs) in enumerate(groups.items()):
            # Align by actual epoch numbers, including interrupted or uneven runs.
            epochs = sorted(set().union(*(set(h["epoch"]) for h, _ in runs)))
            samples = {epoch: [] for epoch in epochs}
            for history, _ in runs:
                for epoch, value in zip(history["epoch"], history[metric]):
                    samples[epoch].append(value)
            means, stds = np.array([stats(samples[e]) for e in epochs]).T
            color = plt.get_cmap("tab10")(index % 10)
            ax.plot(epochs, means, label=display_name(name), color=color)
            ax.fill_between(epochs, means - stds, means + stds, color=color, alpha=0.15)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("CIFAR-100: training curves (mean ± sample SD)")
    save_figure(fig, directory, "training_curves")


def plot_resources(groups, directory):
    keys = ["trainable_params", "total_params", "training_time_sec", "peak_memory_mb"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, key in zip(axes.flat, keys):
        title, unit, scale = SUMMARY_METRICS[key]
        for index, (name, runs) in enumerate(groups.items()):
            values = [r[key] / scale for _, r in runs if key in r]
            if not values:
                continue
            mean, sd = stats(values)
            ax.bar(index, mean, yerr=sd, capsize=4, color=plt.get_cmap("tab10")(index % 10))
            ax.annotate(f"{mean:.2f}", (index, mean + sd), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(len(groups)), [display_name(n) for n in groups], rotation=18, ha="right")
        ax.set(title=title, ylabel=unit)
        ax.margins(y=0.18)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("CIFAR-100: resource costs (mean ± sample SD)")
    save_figure(fig, directory, "resource_comparison")


def export_summary(groups, directory):
    fields = ["configuration", "runs"]
    for key in SUMMARY_METRICS:
        fields.extend([f"{key}_n", f"{key}_mean", f"{key}_std"])
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, runs in groups.items():
            row = {"configuration": name, "runs": len(runs)}
            for key in SUMMARY_METRICS:
                values = [r[key] for _, r in runs if key in r]
                row[f"{key}_n"] = len(values)
                if values:
                    row[f"{key}_mean"], row[f"{key}_std"] = stats(values)
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "results_cifar100_exp2")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    groups = load_experiments(args.input_dir)
    output = args.output_dir or args.input_dir.parent / f"figures_{args.input_dir.name}"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    plot_curves(groups, output)
    plot_accuracy_comparison(groups, output)
    plot_resources(groups, output)
    export_summary(groups, output)
    print(f"Loaded {sum(len(r) for r in groups.values())} runs in {len(groups)} configurations.")
    print(f"Saved PNG/PDF charts and summary.csv to {output.resolve()}")


if __name__ == "__main__":
    main()
