# Dataset for ML training

Place your **CSV dataset** here (or pass its path when training).

## CSV format

- One row per sample.
- **Target column**: one of `label`, `class`, `target`, `category`, `outcome`, `hypertension` — or the last column is used as target.
- **Labels** must be: `ht1`, `ht2`, `nt`, `pt` (hypertension 1, hypertension 2, normal, prehypertension). Values are matched case-insensitive.
- All other columns should be **numeric features** (e.g. PPG-derived features, age, etc.).

Example:

```csv
feature1,feature2,feature3,label
0.12,0.45,0.33,nt
0.89,0.34,0.56,ht1
...
```

## Files

- **dataset_sample.csv** – Small sample you can use to test training. Replace with your real data (e.g. from PPG-BP Database).
- **predictions.csv** – Log of past predictions (do not use as training data).

## Training

From project root:

```bash
cd backend
python train_models.py
```

Or with a specific CSV:

```bash
python train_models.py path/to/your_data.csv
```

Or via API: `POST /api/train` (optional: upload a CSV file or send `{"csv_path": "..."}`).
