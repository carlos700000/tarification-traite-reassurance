"""Paramètres communs du projet (tranche, simulation, graine)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "Motor vehicle insurance data.csv"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42
TEST_SIZE = 0.20

# Traité XoL : le réassureur paie min((Z - M)+, L)
PRIORITY = 2_000.0   # M, priorité (rétention de la cédante)
LIMIT = 7_000.0      # L, portée de la tranche

N_SIM = 10_000       # nombre d'années simulées
SCR_LEVEL = 0.995    # quantile Solvabilité II
