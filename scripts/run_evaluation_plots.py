"""Generate figures for the supported seven-feature GOES release."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep_dataset.cli import main
if __name__ == "__main__":
    main(["plot", *sys.argv[1:]])
