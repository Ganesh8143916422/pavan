"""
Train all ML models (KNN, SVM, XGBoost) from dataset CSV.
Usage:
  python train_models.py                    # use CSV in backend/data (any .csv except predictions.csv)
  python train_models.py path/to/dataset.csv
"""
import sys
import os

# Run from backend directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_models import train_all_models, find_dataset_file, LABELS

def main():
    csv_path = None
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        if not os.path.isfile(csv_path):
            print(f"File not found: {csv_path}")
            sys.exit(1)
    else:
        found = find_dataset_file()
        if found:
            csv_path = found
            print(f"Using dataset: {csv_path}")
        else:
            print("No dataset found. Put a CSV or Excel file in backend/data, or run: python train_models.py <path/to/data.csv or PPG-BP dataset.xlsx>")
            sys.exit(1)

    print("Training KNN, SVM, XGBoost...")
    out = train_all_models(csv_path)
    if not out.get("ok"):
        print("Error:", out.get("error", "Unknown"))
        sys.exit(1)
    print("Training done.")
    print("Samples used:", out.get("n_samples"))
    print("Accuracies:", out.get("accuracies"))
    print("Models saved in backend/models/")

if __name__ == "__main__":
    main()
