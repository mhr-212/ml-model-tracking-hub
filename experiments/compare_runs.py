"""
experiments/compare_runs.py — Run comparison and leaderboard.

Fetches all runs from one or more experiments, produces a ranked
leaderboard printed via ``rich``, and exports a comparison CSV.

Usage
-----
    python experiments/compare_runs.py [--experiment EXPERIMENT_NAME]
                                       [--metric accuracy]
                                       [--top-n 10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)
console = Console()

DEFAULT_EXPERIMENTS = [
    "classification-benchmarks",
    "regression-benchmarks",
    "hpo-random-forest",
]


def fetch_runs(experiment_name: str, metric: str, top_n: int) -> pd.DataFrame:
    """
    Fetch runs from an experiment, sorted by metric (descending).

    Parameters
    ----------
    experiment_name : str
        MLflow experiment name.
    metric : str
        Metric to sort by.
    top_n : int
        Maximum number of runs to return.

    Returns
    -------
    pd.DataFrame
        Ranked runs DataFrame.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        logger.warning("Experiment '%s' not found — skipping", experiment_name)
        return pd.DataFrame()

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=top_n,
    )
    if runs.empty:
        return runs

    runs["experiment"] = experiment_name
    return runs


def print_leaderboard(df: pd.DataFrame, metric: str) -> None:
    """Print a rich leaderboard table for the given runs DataFrame."""
    if df.empty:
        console.print("[yellow]  No runs found.[/yellow]")
        return

    metric_col = f"metrics.{metric}"
    run_name_col = "tags.mlflow.runName"

    available_cols = {
        "Run Name": run_name_col if run_name_col in df.columns else "run_id",
        "Experiment": "experiment",
        "Status": "status",
        metric: metric_col if metric_col in df.columns else None,
    }

    table = Table(header_style="bold magenta", show_lines=False)
    for col_label in available_cols:
        table.add_column(col_label, justify="left" if col_label == "Run Name" else "right")

    for _, row in df.iterrows():
        name_val = str(row.get(available_cols["Run Name"], ""))[:25]
        exp_val = str(row.get("experiment", ""))
        status_val = str(row.get("status", ""))
        metric_raw = available_cols[metric]
        metric_val = f"{row[metric_raw]:.4f}" if metric_raw and metric_raw in row and pd.notna(row[metric_raw]) else "N/A"
        table.add_row(name_val, exp_val, status_val, metric_val)

    console.print(table)


def main(
    experiments: list[str] | None = None,
    metric: str = "accuracy",
    top_n: int = 10,
    output_csv: str | None = None,
) -> None:
    """Fetch runs and print leaderboard."""
    console.rule("[bold cyan]📊 Run Comparison Report[/bold cyan]")

    target_experiments = experiments or DEFAULT_EXPERIMENTS
    all_dfs: list[pd.DataFrame] = []

    for exp_name in target_experiments:
        console.print(f"\n[bold]Experiment:[/bold] {exp_name}")
        df = fetch_runs(exp_name, metric=metric, top_n=top_n)
        print_leaderboard(df, metric=metric)
        if not df.empty:
            all_dfs.append(df)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        csv_path = output_csv or "data/run_comparison.csv"
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(csv_path, index=False)
        console.print(f"\n[bold green]✅  Comparison saved to {csv_path}[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare MLflow runs across experiments")
    parser.add_argument("--experiment", nargs="+", default=None, help="Experiment names to include")
    parser.add_argument("--metric", default="accuracy", help="Metric to rank by")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--output-csv", default=None)
    args = parser.parse_args()
    main(experiments=args.experiment, metric=args.metric, top_n=args.top_n, output_csv=args.output_csv)
