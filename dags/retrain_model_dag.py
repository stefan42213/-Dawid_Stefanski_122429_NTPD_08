"""
DAG do automatycznego re-trenowania modelu ML.

Plik nalezy umiescic w `dags_folder` Airflow (domyslnie ~/airflow/dags/).
DAG odpala 4 taski:

    load_data >> retrain_model >> validate_model >> compare_and_promote

Pipeline:
1. wczytuje nowe dane z data/new_data.csv,
2. trenuje nowa wersje RandomForestClassifier i zapisuje ja z timestampem
   w models/rf_model_<timestamp>.pkl,
3. waliduje accuracy na hold-out splicie,
4. jesli nowy model jest lepszy od models/production/current.pkl -> promuje,
   w przeciwnym razie zostawia jako archiwalny.

Harmonogram: co 1 dzien (mozna zmienic w schedule_interval).
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# Dodaj katalog projektu do sys.path, zeby importowac pipeline.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from pipeline import (  # noqa: E402
    compare_and_promote,
    load_data,
    retrain_model,
    validate_model,
)

DEFAULT_ARGS = {
    "owner": "stefan",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


def _retrain(**ctx):
    data_path = ctx["ti"].xcom_pull(task_ids="load_data")
    return retrain_model(data_path)


def _validate(**ctx):
    payload = ctx["ti"].xcom_pull(task_ids="retrain_model")
    return validate_model(payload)


def _compare(**ctx):
    payload = ctx["ti"].xcom_pull(task_ids="validate_model")
    return compare_and_promote(payload)


with DAG(
    dag_id="retrain_model_dag",
    description="Cykliczny retraining + walidacja + warunkowa promocja modelu ML",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 5, 1),
    schedule_interval="@daily",
    catchup=False,
    tags=["ml", "lab08", "retraining"],
) as dag:

    t1 = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
    )

    t2 = PythonOperator(
        task_id="retrain_model",
        python_callable=_retrain,
    )

    t3 = PythonOperator(
        task_id="validate_model",
        python_callable=_validate,
    )

    t4 = PythonOperator(
        task_id="compare_and_promote",
        python_callable=_compare,
    )

    t1 >> t2 >> t3 >> t4
