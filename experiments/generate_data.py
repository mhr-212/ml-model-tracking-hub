"""
experiments/generate_data.py — Synthetic dataset generator.

Generates labelled classification and regression datasets using
scikit-learn's dataset utilities and saves them to the ``data/``
directory along with companion metadata JSON files.

Usage
-----
    python experiments/generate_data.py [--n-samples 2000] [--seed 42]

Output
------
    data/classification.csv        — binary classification dataset
    data/classification_meta.json  — column schema and provenance
    data/regression.csv            — continuous regression dataset
    data/regression_meta.json      — column schema and provenance
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import StandardScaler

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.logging import get_logger

logger = get_logger(__name__)
console = Console()

DATA_DIR = Path(__file__).parent.parent / "data"


def generate_classification(
    n_samples: int = 2_000,
    n_features: int = 20,
    n_informative: int = 10,
    n_classes: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic binary classification dataset.

    Parameters
    ----------
    n_samples : int
        Total number of rows.
    n_features : int
        Total number of features.
    n_informative : int
        Number of informative features.
    n_classes : int
        Number of target classes.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Dataset with feature columns and a ``target`` column.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=4,
        n_classes=n_classes,
        flip_y=0.02,
        random_state=seed,
    )

    feature_names = [f"feature_{i:02d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    logger.info(
        "Classification dataset — %d samples, %d features, class balance: %s",
        n_samples,
        n_features,
        df["target"].value_counts().to_dict(),
    )
    return df


def generate_regression(
    n_samples: int = 2_000,
    n_features: int = 15,
    n_informative: int = 8,
    noise: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic regression dataset.

    Parameters
    ----------
    n_samples : int
        Total number of rows.
    n_features : int
        Total number of features.
    n_informative : int
        Number of informative features.
    noise : float
        Standard deviation of Gaussian noise added to the output.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Dataset with feature columns and a continuous ``target`` column.
    """
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise * 100,
        random_state=seed,
    )

    feature_names = [f"feature_{i:02d}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    logger.info(
        "Regression dataset — %d samples, %d features, target range: [%.2f, %.2f]",
        n_samples,
        n_features,
        y.min(),
        y.max(),
    )
    return df


def save_dataset(df: pd.DataFrame, name: str) -> Path:
    """
    Save a DataFrame to CSV and write companion metadata JSON.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to save.
    name : str
        Base name (e.g. "classification" → "data/classification.csv").

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / f"{name}.csv"
    meta_path = DATA_DIR / f"{name}_meta.json"

    df.to_csv(csv_path, index=False)

    meta = {
        "name": name,
        "num_rows": len(df),
        "num_cols": len(df.columns),
        "columns": list(df.columns),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "null_counts": df.isnull().sum().to_dict(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info("Saved %s → %s (%d rows)", name, csv_path, len(df))
    return csv_path


def print_summary(cls_df: pd.DataFrame, reg_df: pd.DataFrame) -> None:
    """Print a rich summary table of generated datasets."""
    table = Table(title="📦 Generated Datasets", style="cyan", header_style="bold magenta")
    table.add_column("Dataset", style="bold")
    table.add_column("Rows", justify="right")
    table.add_column("Features", justify="right")
    table.add_column("Target Type")
    table.add_column("Saved To")

    table.add_row(
        "Classification",
        str(len(cls_df)),
        str(len(cls_df.columns) - 1),
        "Binary (0/1)",
        "data/classification.csv",
    )
    table.add_row(
        "Regression",
        str(len(reg_df)),
        str(len(reg_df.columns) - 1),
        "Continuous",
        "data/regression.csv",
    )
    console.print(table)


def main(n_samples: int = 2_000, seed: int = 42) -> None:
    """Entry point — generate and save both datasets."""
    console.rule("[bold cyan]🔬 Synthetic Data Generator[/bold cyan]")

    cls_df = generate_classification(n_samples=n_samples, seed=seed)
    save_dataset(cls_df, "classification")

    reg_df = generate_regression(n_samples=n_samples, seed=seed)
    save_dataset(reg_df, "regression")

    print_summary(cls_df, reg_df)
    console.print("\n[bold green]✅  Datasets ready in data/[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic ML datasets")
    parser.add_argument("--n-samples", type=int, default=2_000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    main(n_samples=args.n_samples, seed=args.seed)
