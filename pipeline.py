"""
LAB08 - logika pipeline'u re-treningu modelu ML.

Modul wystawia 4 funkcje (po jednej na task w DAG-u Airflow):
- load_data         -- wczytuje dane wejsciowe do retreningu
- retrain_model     -- trenuje nowy model i zapisuje go z timestampem
- validate_model    -- liczy accuracy nowego modelu na zbiorze walidacyjnym
- compare_and_promote -- porownuje z modelem produkcyjnym i podmienia
                          go warunkowo (tylko jesli nowy jest lepszy)

Mozna uruchomic recznie z CLI (bez Airflow), zeby sprawdzic ze pipeline
dziala koniec-koniec:

    python3 pipeline.py
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "new_data.csv"
MODELS_DIR = BASE_DIR / "models"
PRODUCTION_DIR = MODELS_DIR / "production"
PRODUCTION_MODEL = PRODUCTION_DIR / "current.pkl"


def load_data() -> str:
    """Task 1: wczytuje dane do retreningu i zwraca sciezke (XCom)."""
    df = pd.read_csv(DATA_PATH)
    print(f"[load_data] wczytano {len(df)} rekordow z {DATA_PATH}")
    print(f"[load_data] kolumny: {list(df.columns)}")
    return str(DATA_PATH)


def retrain_model(data_path: str | None = None) -> str:
    """Task 2: trenuje nowy model i zapisuje go z wersjonowaniem (timestamp)."""
    path = Path(data_path) if data_path else DATA_PATH
    df = pd.read_csv(path)

    X = df.drop("target", axis=1)
    y = df["target"]

    # split podtrzymywany w pamieci po to, by validate_model dzialal
    # na tym samym podziale (przekazujemy go potem przez plik).
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = MODELS_DIR / f"rf_model_{timestamp}.pkl"
    joblib.dump(clf, model_path)

    # zapisujemy tez split walidacyjny zeby task validate mial do czego siegnac
    val_path = MODELS_DIR / f"validation_{timestamp}.pkl"
    joblib.dump({"X_val": X_val, "y_val": y_val}, val_path)

    print(f"[retrain_model] nowy model zapisany: {model_path}")
    return json.dumps({"model": str(model_path), "validation": str(val_path)})


def validate_model(retrain_payload: str) -> str:
    """Task 3: liczy accuracy nowego modelu na zbiorze walidacyjnym."""
    payload = json.loads(retrain_payload)
    model = joblib.load(payload["model"])
    val = joblib.load(payload["validation"])

    preds = model.predict(val["X_val"])
    acc = float(accuracy_score(val["y_val"], preds))
    print(f"[validate_model] accuracy nowego modelu: {acc:.4f}")

    payload["accuracy"] = acc
    return json.dumps(payload)


def compare_and_promote(validate_payload: str) -> str:
    """Task 4: porownuje nowy model z produkcyjnym; jesli lepszy -- promuje."""
    payload = json.loads(validate_payload)
    new_model_path = Path(payload["model"])
    new_acc = payload["accuracy"]

    if PRODUCTION_MODEL.exists():
        old_model = joblib.load(PRODUCTION_MODEL)
        val = joblib.load(payload["validation"])
        old_acc = float(accuracy_score(val["y_val"], old_model.predict(val["X_val"])))
        print(f"[compare] stary produkcyjny accuracy: {old_acc:.4f}")
    else:
        old_acc = -1.0
        print("[compare] brak modelu produkcyjnego -- nowy zostanie promowany")

    if new_acc > old_acc:
        PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(new_model_path, PRODUCTION_MODEL)
        decision = "PROMOTED"
        print(
            f"[compare] {decision}: nowy ({new_acc:.4f}) > stary ({old_acc:.4f}) "
            f"-> {PRODUCTION_MODEL}"
        )
    else:
        decision = "ARCHIVED"
        print(
            f"[compare] {decision}: nowy ({new_acc:.4f}) <= stary ({old_acc:.4f}) "
            f"-> zachowany jako archiwalny w {new_model_path}"
        )

    return json.dumps({**payload, "old_accuracy": old_acc, "decision": decision})


def run_pipeline_locally() -> None:
    """Recznie odpala caly pipeline (bez Airflow) -- do demonstracji."""
    print("=" * 60)
    print("URUCHAMIAM PIPELINE LOKALNIE (bez Airflow)")
    print("=" * 60)
    p1 = load_data()
    p2 = retrain_model(p1)
    p3 = validate_model(p2)
    p4 = compare_and_promote(p3)
    print("=" * 60)
    print("WYNIK:", p4)


if __name__ == "__main__":
    run_pipeline_locally()
