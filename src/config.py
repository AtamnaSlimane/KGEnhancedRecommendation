from pathlib import Path

# config.py is located inside 03_CODE/src/
SRC_DIR = Path(__file__).resolve().parent

CODE_DIR = SRC_DIR.parent

PROJECT_ROOT = CODE_DIR.parent

DATA_DIR = PROJECT_ROOT / "05_DATASETS"

KG_DIR = PROJECT_ROOT / "05_DATASETS" / "kg" / "export_th4"

NOTEBOOKS_DIR = CODE_DIR / "notebooks"

REPORT_DIR = PROJECT_ROOT / "01_REPORT"

print("Project root:", PROJECT_ROOT)
print("Code directory:", CODE_DIR)
print("Dataset directory:", DATA_DIR)
