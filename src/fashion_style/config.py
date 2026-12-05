"""Shared constants. Anything that changes a number lives here or in the pipeline arguments."""
from pathlib import Path

SEED = 42
N_RUNS = 5              # repeated seeds for every result that depends on randomness
N_BOOTSTRAP = 20        # bootstrap resamples for cluster stability (ARI)
N_CI_BOOTSTRAP = 1000   # resamples for 95% intervals on fairness metrics

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = ROOT / "models" / "style_model.joblib"

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
FAMILY_OF_CLASS = {0: "apparel", 1: "apparel", 2: "apparel", 3: "apparel", 4: "apparel",
                   5: "footwear", 6: "apparel", 7: "footwear", 8: "bags", 9: "footwear"}
