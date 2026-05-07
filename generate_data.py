"""
Generator sztucznych danych dla LAB08.

Tworzy:
- data/new_data.csv  -- "nowy" zbior danych do retrenowania,
- models/production/current.pkl -- baseline (slabszy) model produkcyjny.

Dzieki temu pipeline ma realne porownanie i widac w logach,
kiedy nowy model wypiera stary.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "new_data.csv"
PRODUCTION_DIR = BASE_DIR / "models" / "production"
PRODUCTION_MODEL = PRODUCTION_DIR / "current.pkl"


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)

    X, y = make_classification(
        n_samples=600,
        n_features=5,
        n_informative=4,
        n_redundant=0,
        random_state=2026,
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(5)])
    df["target"] = y
    df.to_csv(DATA_PATH, index=False)
    print(f"[ok] zapisano {len(df)} rekordow do {DATA_PATH}")

    # baseline -- celowo slaby (max_depth=2) zeby retraining mial co poprawiac
    weak = DecisionTreeClassifier(max_depth=2, random_state=42)
    weak.fit(df.drop("target", axis=1), df["target"])
    joblib.dump(weak, PRODUCTION_MODEL)
    print(f"[ok] zapisano baseline model produkcyjny: {PRODUCTION_MODEL}")


if __name__ == "__main__":
    main()
