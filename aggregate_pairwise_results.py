from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def collect_metrics(input_dir: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in input_dir.glob("*/metrics.json"):
        rows.append(pd.read_json(metrics_path, typ="series").to_dict())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_grouped_summary(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    group_cols = ["algo", "problem", "size"]
    metric_cols = [
        "fixed_test_cost_estimate",
        "fixed_test::test/reward",
        "fixed_test::test::wall_time_s",
        "train_wall_time_s",
    ]
    available = [c for c in metric_cols if c in df.columns]
    grouped = df.groupby(group_cols)[available].agg(["mean", "std", "min", "max"])
    grouped.to_csv(outdir / "grouped_summary.csv")
    return grouped


def write_latex_tables(df: pd.DataFrame, outdir: Path):
    pivot_cost = df.pivot_table(index=["problem", "size"], columns="algo", values="fixed_test_cost_estimate", aggfunc=["mean", "std"])
    (outdir / "table_fixed_test_cost.tex").write_text(pivot_cost.to_latex(float_format=lambda x: f"{x:.6f}"), encoding="utf-8")

    pivot_time = df.pivot_table(index=["problem", "size"], columns="algo", values="train_wall_time_s", aggfunc=["mean", "std"])
    (outdir / "table_train_time.tex").write_text(pivot_time.to_latex(float_format=lambda x: f"{x:.2f}"), encoding="utf-8")


def make_barplots(df: pd.DataFrame, outdir: Path):
    for problem in sorted(df["problem"].unique()):
        sub = df[df["problem"] == problem].copy()
        if sub.empty:
            continue
        grouped = sub.groupby(["size", "algo"], as_index=False)["fixed_test_cost_estimate"].mean()
        fig, ax = plt.subplots(figsize=(10, 5))
        for size in sorted(grouped["size"].unique()):
            size_df = grouped[grouped["size"] == size]
            ax.plot(size_df["algo"], size_df["fixed_test_cost_estimate"], marker="o", label=f"{problem.upper()}-{size}")
        ax.set_title(f"Mean fixed-test cost by algorithm: {problem.upper()}")
        ax.set_ylabel("Estimated cost (-reward)")
        ax.set_xlabel("Algorithm")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / f"plot_cost_{problem}.png", dpi=200)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Aggregate pairwise benchmark results into CSV, LaTeX, and plots")
    p.add_argument("--input_dir", type=str, default="outputs/pairwise_article_benchmark")
    p.add_argument("--output_dir", type=str, default="outputs/pairwise_article_benchmark/analysis")
    args = p.parse_args()

    input_dir = Path(args.input_dir)
    outdir = ensure_outdir(Path(args.output_dir))

    df = collect_metrics(input_dir)
    if df.empty:
        raise SystemExit("No metrics.json files found")

    df.to_csv(outdir / "raw_runs.csv", index=False)
    write_grouped_summary(df, outdir)
    write_latex_tables(df, outdir)
    make_barplots(df, outdir)
    print(f"Analysis written to: {outdir}")


if __name__ == "__main__":
    main()
