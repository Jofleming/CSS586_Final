from __future__ import annotations
import argparse
import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import get_rfmid_paths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    args = parser.parse_args()

    paths = get_rfmid_paths(args.data_root)
    for k, p in paths.items():
        print(f"{k}: {p} -> {'OK' if p.exists() else 'MISSING'}")

    for split_name, csv_key in [("train", "train_csv"), ("val", "val_csv"), ("test", "test_csv")]:
        df = pd.read_csv(paths[csv_key])
        print(f"\n{split_name.upper()} rows: {len(df)}")
        print(f"Disease_Risk counts:\n{df['Disease_Risk'].value_counts().sort_index()}")
        example_id = str(df.iloc[0]['ID'])
        image_dir = paths[f"{split_name}_img_dir"]
        img_path = image_dir / f"{example_id}.png"
        print(f"Example image: {img_path} -> {'OK' if img_path.exists() else 'MISSING'}")

if __name__ == "__main__":
    main()
