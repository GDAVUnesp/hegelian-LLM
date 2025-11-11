from pathlib import Path

# ---- CONFIG ----
base_dir = Path(__file__).parent / "data"
base_dir.mkdir(exist_ok=True)

# ---- GLOBAL FAILURE TRACKER ----
model_failures = {}
