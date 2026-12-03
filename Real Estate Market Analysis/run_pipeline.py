"""Run all phases end-to-end: ETL -> features -> EDA -> model training."""
import subprocess, sys
from pathlib import Path

src = Path(__file__).parent / "src"
for step in ["etl.py", "features.py", "eda.py", "train.py"]:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, step], cwd=src, check=True)
