from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODE_NAMES = {
    "full": "Standard FFN",
    "no_ffn": "No-FFN",
    "identity": "Identity-FFN",
}

COLORS = {
    "full": "#2878B5",
    "no_ffn": "#D95319",
    "identity": "#3A923A",
}

METRICS = [
    ("train_acc", "Training accuracy (%)"),
    ("val_acc", "Validation accuracy (%)"),
    ("train_loss", "Training loss"),
    ("val_loss", "Validation loss"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def read_result(path):
    """读取 key: value 或 key=value 格式的 result.txt。"""
    result = {}

    if not path.exists():
        return result

    text = path.read_text(encoding="utf-8-sig")

    for line in text.splitlines():
        match = re.match(
            r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*(.*?)\s*$",
            line,
        )
        if match:
            result[match.group(1).lower()] = match.group(2)

    return result


def number(value):
    """将数字字符串转换成浮点数，兼容百分号和千位逗号。"""
    if value is None:
        return np.nan

    cleaned = str(value).strip().replace(",", "").replace("%", "")

    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return np.nan


def save_figure(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def format_mean_std(mean, std, decimals=2):
    if pd.isna(mean):
        return "N/A"
    if pd.isna(std):
        return f"{mean:.{decimals}f} (n=1)"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def main():
    parser = argparse.ArgumentParser(
        description="Summarize CIFAR-100 FFN ablation results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="包含九组实验子目录的文件夹",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("comparison_cifar100"),
        help="汇总表格和图片的保存目录",
    )
    args = parser.parse_args()

    root = args.results_dir.resolve()
    out = args.save_dir.resolve()

    if not root.is_dir():
        raise SystemExit(f"结果目录不存在：{root}")

    out.mkdir(parents=True, exist_ok=True)

    rows = []
    histories = {mode: [] for mode in MODE_NAMES}
    warnings = []

    for mode, model_name in MODE_NAMES.items():
        for seed in (1, 2, 3):
            run_dir = root / f"{mode}_seed{seed}"
            history_path = run_dir / "history.csv"
            result_path = run_dir / "result.txt"

            if not history_path.exists():
                warnings.append(f"缺少历史记录：{history_path}")
                continue

            try:
                history = pd.read_csv(history_path)
                history.columns = [
                    str(c).strip().lower() for c in history.columns
                ]

                required = ["epoch"] + [key for key, _ in METRICS]
                missing = [c for c in required if c not in history.columns]

                if missing:
                    warnings.append(
                        f"{history_path} 缺少字段：{missing}"
                    )
                    continue

                for column in required:
                    history[column] = pd.to_numeric(
                        history[column]
                        .astype(str)
                        .str.replace("%", "", regex=False),
                        errors="coerce",
                    )

                if history[required].isna().any().any():
                    warnings.append(
                        f"{history_path} 含空值或非数字，请检查；该次暂不纳入统计"
                    )
                    continue

                history = history.sort_values("epoch")

                if history.empty or history["epoch"].duplicated().any():
                    warnings.append(
                        f"{history_path} 为空或存在重复 epoch，暂不纳入统计"
                    )
                    continue

            except Exception as exc:
                warnings.append(f"读取失败：{history_path}；{exc}")
                continue

            result = read_result(result_path)

            if not result:
                warnings.append(
                    f"{result_path} 不存在或无法解析；测试指标可能为空"
                )

            # 前面的训练代码将准确率保存为百分数，此处不再乘以100。
            best_index = history["val_acc"].idxmax()
            best = history.loc[best_index]
            last = history.iloc[-1]

            row = {
                "mode": mode,
                "model": model_name,
                "seed": seed,
                "epochs_recorded": len(history),
                "last_epoch": int(last["epoch"]),
                "best_epoch": int(best["epoch"]),
                "best_val_acc": float(best["val_acc"]),
                "train_acc_at_best_val": float(best["train_acc"]),
                "train_loss_at_best_val": float(best["train_loss"]),
                "val_loss_at_best_val": float(best["val_loss"]),
                "final_train_acc": float(last["train_acc"]),
                "final_val_acc": float(last["val_acc"]),
                "final_train_loss": float(last["train_loss"]),
                "final_val_loss": float(last["val_loss"]),
                "test_acc": number(result.get("test_acc")),
                "test_loss": number(result.get("test_loss")),
                "total_params": number(result.get("total_params")),
                "trainable_params": number(result.get("trainable_params")),
            }

            saved_best = number(result.get("best_val_acc"))
            if np.isfinite(saved_best) and not np.isclose(
                saved_best, row["best_val_acc"], atol=0.02
            ):
                warnings.append(
                    f"{run_dir.name}：result.txt 与 history.csv 的最佳验证"
                    f"准确率不一致，请检查。本表使用 history.csv 的最大值。"
                )

            rows.append(row)
            histories[mode].append((seed, history))

    if not rows:
        raise SystemExit(
            "未读取到有效实验。\n"
            f"请检查 {root} 下是否有 full_seed1/history.csv 等文件。"
        )

    runs = pd.DataFrame(rows)

    # 保存每次运行的完整数值结果。
    runs.to_csv(
        out / "all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    numeric_metrics = [
        "best_val_acc",
        "test_acc",
        "test_loss",
        "final_train_acc",
        "final_val_acc",
        "final_train_loss",
        "final_val_loss",
        "total_params",
        "trainable_params",
    ]

    summary_rows = []

    for mode, model_name in MODE_NAMES.items():
        group = runs[runs["mode"] == mode]
        if group.empty:
            continue

        record = {
            "mode": mode,
            "model": model_name,
            "runs": len(group),
            "test_runs": int(group["test_acc"].count()),
        }

        for metric in numeric_metrics:
            values = group[metric].dropna()
            record[f"{metric}_mean"] = values.mean()
            # 样本标准差；只有一次运行时不伪造为0。
            record[f"{metric}_std"] = values.std(ddof=1)

        summary_rows.append(record)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        out / "summary_numeric.csv",
        index=False,
        encoding="utf-8-sig",
    )

    display_rows = []

    for _, row in summary.iterrows():
        display_rows.append({
            "Model": row["model"],
            "Runs": int(row["runs"]),
            "Test runs": int(row["test_runs"]),
            "Best val acc (%)": format_mean_std(
                row["best_val_acc_mean"],
                row["best_val_acc_std"],
            ),
            "Test acc (%)": format_mean_std(
                row["test_acc_mean"],
                row["test_acc_std"],
            ),
            "Final train acc (%)": format_mean_std(
                row["final_train_acc_mean"],
                row["final_train_acc_std"],
            ),
            "Test loss": format_mean_std(
                row["test_loss_mean"],
                row["test_loss_std"],
                decimals=4,
            ),
        })

    display = pd.DataFrame(display_rows)
    display.to_csv(
        out / "summary_readable.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== 九次实验结果 ==========\n")
    print(
        runs[[
            "model", "seed", "last_epoch", "best_epoch",
            "best_val_acc", "test_acc", "final_train_acc",
        ]].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    print("\n========== 各模型：均值 ± 样本标准差 ==========\n")
    print(display.to_string(index=False))

    # 图1：各模型跨seed的平均曲线及±1个标准差。
    # 仅使用同一模型所有seed共同记录的epoch，避免后半段样本数变化。
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (metric, ylabel) in zip(axes.flat, METRICS):
        for mode, model_name in MODE_NAMES.items():
            items = histories[mode]
            if not items:
                continue

            series = [
                history.set_index("epoch")[metric].rename(f"seed{seed}")
                for seed, history in items
            ]
            aligned = pd.concat(series, axis=1, join="inner").sort_index()

            if aligned.empty:
                warnings.append(f"{model_name} 没有共同epoch，无法画平均曲线")
                continue

            if any(len(aligned) != len(h) for _, h in items):
                warning = (
                    f"{model_name} 各seed的epoch不一致，"
                    "平均曲线仅展示共同记录的epoch"
                )
                if warning not in warnings:
                    warnings.append(warning)

            x = aligned.index.to_numpy(dtype=float)
            mean = aligned.mean(axis=1).to_numpy()

            ax.plot(
                x, mean, color=COLORS[mode], linewidth=1.8,
                label=f"{model_name} (n={len(items)})",
            )

            if len(items) > 1:
                std = aligned.std(axis=1, ddof=1).to_numpy()
                ax.fill_between(
                    x, mean - std, mean + std,
                    color=COLORS[mode], alpha=0.15,
                )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    save_figure(fig, out, "mean_training_curves")

    # 图2：每种模型单独一张图，保留三个seed的实际曲线。
    for mode, model_name in MODE_NAMES.items():
        if not histories[mode]:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        for ax, (metric, ylabel) in zip(axes.flat, METRICS):
            for seed, history in histories[mode]:
                ax.plot(
                    history["epoch"],
                    history[metric],
                    linewidth=1.4,
                    label=f"Seed {seed}",
                )
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend()

        save_figure(fig, out, f"{mode}_seed_curves")

    # 图3：最佳验证准确率、测试准确率对比。
    # 柱高为均值，误差线为样本标准差，散点为每个seed的结果。
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, ylabel in [
        (axes[0], "best_val_acc", "Best validation accuracy (%)"),
        (axes[1], "test_acc", "Test accuracy (%)"),
    ]:
        available_modes = [
            mode for mode in MODE_NAMES
            if runs.loc[runs["mode"] == mode, metric].notna().any()
        ]

        if not available_modes:
            ax.text(
                0.5, 0.5, "No recorded data",
                ha="center", va="center", transform=ax.transAxes,
            )
            ax.set_ylabel(ylabel)
            continue

        for position, mode in enumerate(available_modes):
            values = runs.loc[
                runs["mode"] == mode, metric
            ].dropna().to_numpy()

            mean = values.mean()
            std = values.std(ddof=1) if len(values) > 1 else np.nan

            ax.bar(
                position, mean, width=0.58,
                color=COLORS[mode], alpha=0.75,
            )

            if np.isfinite(std):
                ax.errorbar(
                    position, mean, yerr=std,
                    fmt="none", color="black", capsize=5,
                )

            offsets = (
                np.linspace(-0.12, 0.12, len(values))
                if len(values) > 1 else np.array([0.0])
            )
            ax.scatter(
                position + offsets, values,
                color="black", s=25, zorder=4,
            )

            label = (
                f"{mean:.2f} ± {std:.2f}"
                if np.isfinite(std) else f"{mean:.2f}"
            )
            ax.annotate(
                label,
                (position, mean + (std if np.isfinite(std) else 0)),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

        ax.set_xticks(range(len(available_modes)))
        ax.set_xticklabels([MODE_NAMES[m] for m in available_modes])
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.22)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    save_figure(fig, out, "accuracy_comparison")

    # 图4：结果表图片。
    fig, ax = plt.subplots(figsize=(15, 2.8))
    ax.axis("off")

    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        if r == 0:
            cell.set_facecolor("#E8EEF5")
            cell.set_text_props(weight="bold")

    save_figure(fig, out, "results_table")

    if len(runs) != 9:
        warnings.append(
            f"预期9次实验，目前仅成功读取{len(runs)}次，请检查是否缺文件"
        )

    if runs["test_acc"].isna().any():
        warnings.append(
            "部分测试准确率缺失：本脚本只读取已有结果，不会自动测试best.pt"
        )

    if warnings:
        print("\n========== 需要检查的项目 ==========\n")
        for message in warnings:
            print(f"- {message}")

    print(f"\n结果已保存到：{out}\n")


if __name__ == "__main__":
    main()