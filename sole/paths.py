"""Repository paths: robot assets, sensor data and trained models live under data/ at the repository root."""

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")
