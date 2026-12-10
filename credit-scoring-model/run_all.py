"""One-command setup: generate data (if missing) and train all models.

Usage:  python run_all.py
"""
import sys

from src import config
from src.data_generator import generate_dataset
from src.train import main as train_main


def main() -> int:
    if not config.DATA_PATH.exists():
        print("No dataset found - generating a synthetic one...")
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(config.DATA_PATH, index=False)
    else:
        print(f"Using existing dataset: {config.DATA_PATH}")
    code = train_main()
    if code == 0:
        print("\nAll done. Launch the app with:  streamlit run app.py")
    return code


if __name__ == "__main__":
    sys.exit(main())
