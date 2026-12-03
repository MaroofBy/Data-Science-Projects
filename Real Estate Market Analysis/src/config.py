from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REFERENCE = ROOT / "data" / "reference"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

SQFT_TO_SQM = 0.092903
OUTLIER_Q = (0.01, 0.99)      # trim bottom/top 1%
MIN_QUALITY = {"ok", "low"}   # drop rows flagged "insufficient"
RANDOM_STATE = 42
