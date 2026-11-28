"""Central configuration: paths, column names and the chart palette."""
from __future__ import annotations

from pathlib import Path

# ------------------------------------------------------------------ paths ---
ROOT = Path(__file__).resolve().parents[2]   # src/common/config.py -> project root
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
ARTIFACTS_DIR = ROOT / "artifacts"        # data caches only (never a model)
REPORTS_DIR = ROOT / "reports"            # eda/, t5_detector/
THEMES_XLSX = DOCS_DIR / "dictionnaire_thematiques_parlement.xlsx"
SPLITS = ("x_train", "x_test", "x_italia")   # file name prefixes (case-insensitive)

# ---------------------------------------------------------------- columns ---
ID, TEXT, DATE, SOURCE = "id", "clean_text", "date", "source"
# Hidden leaderboard targets. There is NO y_train: the task is unsupervised.
VALENCE, AROUSAL = "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"
TARGETS = [VALENCE, AROUSAL]
AXES = {"valence": ("V", VALENCE), "arousal": ("A", AROUSAL)}   # axis -> (NRC letter, target)

PARLIAMENTS = ["assemblee", "senat", "uk_commons", "us_congress", "italia"]
PARLIAMENT_LABELS = {"assemblee": "Assemblée nationale", "senat": "Sénat",
                     "uk_commons": "UK Commons", "us_congress": "US Congress", "italia": "Italia"}

# ------------------------------------------------- chart palette & chrome ---
# Validated categorical order (fixed slot per parliament: colour follows the entity).
PALETTE = {"assemblee": "#2a78d6", "senat": "#eb6834", "uk_commons": "#1baf7a",
           "us_congress": "#eda100", "italia": "#e87ba4"}
AXIS_COLORS = {"valence": "#2a78d6", "arousal": "#eb6834"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb"}
# ordinal (discrete ordered bins): starts at step 250 so the lightest bin stays visible
ORDINAL = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f0a3a2", "#e34948", "#a32a2a"]
