# Laboratorium 08 -- Automatyczny re-training modeli ML z Apache Airflow

> **Politechnika Bydgoska im. Jana i Jedrzeja Sniadeckich**
> Wydzial Telekomunikacji, Informatyki i Elektrotechniki
> Przedmiot: *Nowoczesne Technologie Przetwarzania Danych*

---

## Spis tresci

1. [Cel cwiczenia](#cel-cwiczenia)
2. [Struktura projektu](#struktura-projektu)
3. [Zadanie 1 -- Konfiguracja Airflow](#zadanie-1--konfiguracja-srodowiska-apache-airflow)
4. [Zadanie 2 -- DAG do re-trenowania](#zadanie-2--prosty-dag-do-re-trenowania-modelu)
5. [Zadanie 3 -- Walidacja i warunkowa wymiana modelu](#zadanie-3--walidacja-i-warunkowa-wymiana-modelu)
6. [Wnioski](#wnioski)
7. [Uruchomienie lokalne](#uruchomienie-lokalne)

---

## Cel cwiczenia

Celem laboratorium bylo:

- automatyczne **re-trenowanie modeli ML** w odpowiednich odstepach czasu lub w reakcji na zdarzenia,
- harmonogramowanie tych zadan za pomoca **Apache Airflow** (DAG-i),
- **wersjonowanie** nowo wytrenowanych modeli w celu utrzymywania porzadku i szybkiego przywracania wczesniejszych wersji.

## Struktura projektu

```
lab08/
├── dags/
│   └── retrain_model_dag.py   # DAG Airflow (Zadanie 2 + 3)
├── data/
│   └── new_data.csv           # nowe dane do retreningu
├── models/
│   ├── production/
│   │   └── current.pkl        # aktualny model produkcyjny
│   ├── rf_model_<ts>.pkl      # wersjonowane snapshoty (timestamp)
│   └── validation_<ts>.pkl    # zapisany split walidacyjny
├── pipeline.py                # logika 4 taskow + lokalny runner (bez Airflow)
├── generate_data.py           # generator danych + baseline modelu
├── requirements.txt
└── README.md                  # niniejsze sprawozdanie
```

> **Uwaga organizacyjna:** zeby pipeline byl testowalny niezaleznie od Airflow, logika kazdego taska jest w `pipeline.py` jako zwykla funkcja. DAG (`dags/retrain_model_dag.py`) jest tylko cienka warstwa, ktora woluje te funkcje przez `PythonOperator` i przekazuje wyniki przez **XCom**.

---

## Zadanie 1 -- Konfiguracja srodowiska Apache Airflow

Apache Airflow zostal skonfigurowany w lokalnym wirtualnym srodowisku Python wedlug instrukcji z dokumentacji.

### Instalacja i inicjalizacja

```bash
# 1. wirtualenv
python3 -m venv ~/airflow-venv
source ~/airflow-venv/bin/activate

# 2. wskaznik na katalog metadanych Airflow
export AIRFLOW_HOME=~/airflow

# 3. instalacja (constraints zeby uniknac konfliktow zaleznosci)
AIRFLOW_VERSION=2.9.3
PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
CONSTRAINTS="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PY_VERSION}.txt"
pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINTS}"

# 4. inicjalizacja bazy + utworzenie uzytkownika admin
airflow db init
airflow users create \
    --username admin --password admin \
    --firstname Admin --lastname User \
    --role Admin --email admin@example.com
```

### Uruchomienie webservera i schedulera

W dwoch osobnych terminalach:

```bash
airflow webserver -p 8080      # UI dostepny na http://localhost:8080
airflow scheduler              # silnik wykonujacy DAGi
```

### Wskazanie katalogu DAG-ow

W `~/airflow/airflow.cfg`:

```
[core]
dags_folder = /home/stefan/Desktop/PBS/Lab_Leonid/lab08/dags
```

(alternatywnie: `export AIRFLOW__CORE__DAGS_FOLDER=...`).

Po restarcie schedulera DAG `retrain_model_dag` pojawia sie w UI Airflow w zakladce **DAGs**.

---

## Zadanie 2 -- Prosty DAG do re-trenowania modelu

DAG (`dags/retrain_model_dag.py`) sklada sie z czterech taskow polaczonych liniowo:

```
load_data >> retrain_model >> validate_model >> compare_and_promote
```

### load_data

Wczytuje `data/new_data.csv` (sztuczne dane z `make_classification`, 600 probek, 5 cech, klasyfikacja binarna), wypisuje rozmiar i kolumny, zwraca sciezke przez XCom.

### retrain_model

Trenuje `RandomForestClassifier(random_state=42)` na 75% danych, **zapisuje model z timestampem** w nazwie pliku:

```python
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"models/rf_model_{timestamp}.pkl"
joblib.dump(clf, model_path)
```

Dzieki temu mamy **wersjonowanie** -- kazdy run zostawia wlasny artefakt i mozna w kazdej chwili przywrocic wczesniejsza wersje.

### Harmonogram

```python
with DAG(
    dag_id="retrain_model_dag",
    schedule_interval="@daily",      # raz na dobe
    start_date=datetime(2026, 5, 1),
    catchup=False,
    ...
) as dag:
    ...
```

W srodowisku produkcyjnym mozna zmienic na `"@weekly"`, `"@hourly"` albo wyrazenie cron typu `"0 3 * * *"` (codziennie o 3:00).

---

## Zadanie 3 -- Walidacja i warunkowa wymiana modelu

DAG zostal rozszerzony o dwa kolejne taski.

### validate_model

Liczy accuracy nowego modelu na **zbiorze walidacyjnym** (25% hold-outu zapisane w `models/validation_<ts>.pkl`):

```python
preds = model.predict(val["X_val"])
acc = accuracy_score(val["y_val"], preds)
```

### compare_and_promote

Porownuje accuracy nowego modelu z modelem produkcyjnym (`models/production/current.pkl`):

- jesli **nowy lepszy** -> kopiuje go do `models/production/current.pkl` (decyzja `PROMOTED`),
- jesli **gorszy lub rowny** -> zostaje tylko jako archiwalny snapshot z timestampem (decyzja `ARCHIVED`).

```python
if new_acc > old_acc:
    shutil.copy2(new_model_path, PRODUCTION_MODEL)   # PROMOTED
else:
    pass                                              # ARCHIVED
```

### Demonstracja obu scenariuszy

Wynik pierwszego uruchomienia (baseline = slabe `DecisionTreeClassifier(max_depth=2)`):

```
[load_data] wczytano 600 rekordow z data/new_data.csv
[retrain_model] nowy model zapisany: models/rf_model_20260507_105030.pkl
[validate_model] accuracy nowego modelu: 0.9133
[compare] stary produkcyjny accuracy: 0.8200
[compare] PROMOTED: nowy (0.9133) > stary (0.8200) -> models/production/current.pkl
```

Wynik drugiego uruchomienia (nowy model rowny aktualnemu produkcyjnemu):

```
[validate_model] accuracy nowego modelu: 0.9133
[compare] stary produkcyjny accuracy: 0.9133
[compare] ARCHIVED: nowy (0.9133) <= stary (0.9133)
          -> zachowany jako archiwalny w models/rf_model_20260507_105041.pkl
```

Obie sciezki dzialaja poprawnie.

---

## Wnioski

- **Apache Airflow** swietnie nadaje sie do harmonogramowania powtarzalnych zadan ML -- DAG opisuje pipeline deklaratywnie, a scheduler dba o jego cykliczne uruchamianie i logowanie kazdego runu.
- Rozdzielenie logiki taskow (`pipeline.py`) od definicji DAG-a (`dags/retrain_model_dag.py`) sprawia, ze pipeline mozna **testowac jednostkowo** i odpalic recznie bez Airflow -- bardzo praktyczne podczas developmentu.
- **Wersjonowanie po timestampie** (`rf_model_<YYYYMMDD_HHMMSS>.pkl`) jest najprostszym dzialajacym rozwiazaniem; w bardziej dojrzalym srodowisku warto zastapic je MLflow / DVC / Weights & Biases, ktore dodaja metadane i UI do porownywania wersji.
- **Warunkowa promocja** chroni produkcje przed regresja jakosci -- nowy model trafia do produkcji tylko jesli faktycznie pobil baseline. Mozna ten mechanizm rozszerzyc o:
  - wieksza liczbe metryk (precision/recall/F1, AUC),
  - testy na osobnym zbiorze typu *holdout-from-prod*,
  - manualna akceptacje (`BranchPythonOperator` + zatwierdzenie reviewera).
- W srodowisku produkcyjnym warto polaczyc to z monitoringiem z LAB07 -- DAG moze byc **uruchamiany reaktywnie** (np. gdy raport Evidently wykryje data drift).

---

## Uruchomienie lokalne

### Bez Airflow (szybka demonstracja pipeline'u)

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
python3 generate_data.py    # tworzy dane + baseline produkcyjny
python3 pipeline.py         # odpala caly pipeline koniec-koniec
```

### Z Airflow (pelne srodowisko)

1. Wykonac kroki z [Zadania 1](#zadanie-1--konfiguracja-srodowiska-apache-airflow).
2. Ustawic `dags_folder` na `lab08/dags/`.
3. W UI Airflow (`http://localhost:8080`) wlaczyc DAG `retrain_model_dag` i recznie uruchomic *Trigger DAG*.
4. Logi kazdego taska podgladnac w `Graph View` -> task -> `Log`.
