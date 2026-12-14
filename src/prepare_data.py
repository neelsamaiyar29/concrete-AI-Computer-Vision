"""Validate raw class folders and create deterministic train/val/test splits."""
from pathlib import Path
import json
from src.data_loader import inspect_dataset, split_files

if __name__ == "__main__":
    root = Path("data/raw")
    report = inspect_dataset(root)
    summary = {key: value for key, value in report.items() if key != "duplicates"}
    summary["exact_duplicate_groups"] = len(report["duplicates"])
    print(json.dumps(summary, indent=2))
    print(json.dumps(split_files(root, Path("data"), seed=42), indent=2))
