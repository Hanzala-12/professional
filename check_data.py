from pathlib import Path

# Auto-detect repository root
ROOT = Path.cwd()
DATA_DIR = ROOT / "data" / "raw" / "MachineLearningCVE"

print(f"Looking for data in: {DATA_DIR}")
print(f"Exists: {DATA_DIR.exists()}")

if DATA_DIR.exists():
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    print(f"CSV files found: {len(csv_files)}")
    for f in csv_files:
        print(f"  {f.name}")
else:
    print("Data directory does not exist. Please download CIC-IDS2017 dataset.")
    print(f"Expected location: {DATA_DIR}")
