"""
generate_synthetic_data.py
--------------------------------

This script generates a synthetic dataset of financial transactions for use in
anti‑money‑laundering (AML) anomaly detection experiments.  The goal is to
simulate normal consumer spending patterns as well as a small fraction of
anomalous transactions that may represent money laundering activity.

Features
========
* **amount** – the transaction amount in Canadian dollars.  Normal
  transactions follow a log‑normal distribution while anomalies are drawn
  from a much wider distribution to simulate unusually large or small
  transfers.
* **location_distance** – distance (in kilometres) between the merchant’s
  location and the customer’s typical location.  Most transactions occur
  close to home; anomalous transactions occur far away.
* **frequency** – the number of transactions the customer has made with this
  merchant in the past 30 days.  Structuring behaviour often involves
  repeated small deposits or purchases, leading to high frequency counts.
* **merchant_type** – categorical variable indicating the type of merchant.
  A handful of common merchant categories are encoded as strings.  The
  synthetic data includes typical distributions of merchant types as well as
  outlier categories that appear rarely and may be suspicious.
* **label** – binary target indicating whether a transaction is anomalous
  (1) or normal (0).  Approximately 5 % of the records are labelled as
  anomalies.

The resulting dataset is saved as a CSV file in the same directory as
``generate_synthetic_data.py``.  Running this script will overwrite any
existing file with the same name.

Example
-------
To generate the data set, run from a terminal:

```
python generate_synthetic_data.py --n_samples 10000 --out_file transactions.csv
```

This will create ``transactions.csv`` containing 10 000 rows of synthetic
transaction data.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_transactions(n_samples: int = 10000, anomaly_frac: float = 0.05) -> pd.DataFrame:
    """Generate a synthetic transaction dataset.

    Parameters
    ----------
    n_samples : int, default=10000
        Number of transactions to generate.
    anomaly_frac : float, default=0.05
        Fraction of transactions to label as anomalies.  The remainder are
        considered normal.

    Returns
    -------
    pandas.DataFrame
        DataFrame with columns ``amount``, ``location_distance``, ``frequency``,
        ``merchant_type`` and ``label``.
    """
    rng = np.random.default_rng(seed=42)

    # Determine number of anomalies
    n_anom = int(n_samples * anomaly_frac)
    n_norm = n_samples - n_anom

    # Generate amounts
    # Normal transactions: log‑normal distribution with median around 50 CAD
    normal_amounts = rng.lognormal(mean=3.7, sigma=0.5, size=n_norm)
    # Anomalies: heavy‑tailed distribution with extreme values
    anomalous_amounts = rng.lognormal(mean=5.0, sigma=1.2, size=n_anom)

    # Generate location distances (km)
    normal_dist = rng.gamma(shape=2.0, scale=2.0, size=n_norm)  # typical distances ~4 km
    anomalous_dist = rng.gamma(shape=5.0, scale=10.0, size=n_anom)  # far away transactions

    # Generate frequency (number of transactions with this merchant in last 30 days)
    normal_freq = rng.poisson(lam=2.0, size=n_norm)
    anomalous_freq = rng.poisson(lam=15.0, size=n_anom)  # structuring -> many small transactions

    # Merchant types
    merchant_types = [
        "grocery", "electronics", "travel", "entertainment",
        "restaurant", "clothing", "luxury", "cash_transfer",
    ]
    # Typical distribution of merchant types for normal transactions
    normal_merchant_probs = np.array([0.25, 0.15, 0.10, 0.10, 0.15, 0.15, 0.05, 0.05])
    normal_merchants = rng.choice(merchant_types, size=n_norm, p=normal_merchant_probs)
    # For anomalies, emphasise luxury and cash transfer categories
    anomalous_merchant_probs = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.35, 0.35])
    anomalous_merchants = rng.choice(merchant_types, size=n_anom, p=anomalous_merchant_probs)

    # Assemble dataset
    data_dict = {
        "amount": np.concatenate([normal_amounts, anomalous_amounts]),
        "location_distance": np.concatenate([normal_dist, anomalous_dist]),
        "frequency": np.concatenate([normal_freq, anomalous_freq]),
        "merchant_type": np.concatenate([normal_merchants, anomalous_merchants]),
        "label": np.concatenate([
            np.zeros(n_norm, dtype=int),
            np.ones(n_anom, dtype=int),
        ]),
    }
    df = pd.DataFrame(data_dict)
    # Shuffle the dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic AML transaction data")
    parser.add_argument("--n_samples", type=int, default=10000, help="Number of transactions to generate")
    parser.add_argument("--out_file", type=str, default="transactions.csv", help="Output CSV filename")
    parser.add_argument("--anomaly_frac", type=float, default=0.05, help="Fraction of anomalies")
    args = parser.parse_args()

    df = generate_synthetic_transactions(n_samples=args.n_samples, anomaly_frac=args.anomaly_frac)
    out_path = Path(__file__).parent / args.out_file
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic data to {out_path}")


if __name__ == "__main__":
    main()