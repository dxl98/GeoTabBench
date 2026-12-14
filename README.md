# GeoTabBench

A curated benchmark of 62 empirical geospatial tabular datasets (38 regression, 13 binary classification, 11 multiclass classification) and a unified evaluation framework comparing 27 general tabular and spatially explicit models under paired 5-fold random and Voronoi spatial block cross-validation.

## Structure

```text
GeoTabBench/
├── data/
│   ├── metadata/dataset_registry.csv   # Dataset provenance and spatial meta-features
│   ├── parquet/{regression,binary,multiclass}/
│   └── csv/{regression,binary,multiclass}/
├── geotabbench/
│   ├── models.py                       # 27 standardized models
│   ├── spatial_cv.py                   # Random and Voronoi spatial block splitters
│   └── metrics.py                      # Accuracy, calibration, Moran's I, DSI, DG, SIE
├── run_benchmark.py                    # Dual-CV nested HPO benchmark runner
├── evaluate.py                         # Bradley-Terry Elo, Friedman-Nemenyi, Wilcoxon tests
└── requirements.txt
```

## Data Schema

Each dataset table is archived in Apache Parquet and CSV formats with projected coordinates in kilometers (`coord_x`, `coord_y`), response (`target`), frozen 5-fold split indices (`fold_random`, `fold_spatial`), and non-coordinate covariates (`f00_*`, ...).

## Install

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Usage

Run the benchmark on selected datasets or the full suite:

```bash
python run_benchmark.py --datasets reg_meuse_topsoil_zinc --models Linear_Coord CatBoost_Coord GWR
python run_benchmark.py --tasks regression binary multiclass --cv random spatial
```

Aggregate logs into leaderboards and statistical tests:

```bash
python evaluate.py --results-dir results --output-dir results/summary
```

## License

MIT
