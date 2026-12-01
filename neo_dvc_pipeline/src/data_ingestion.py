"""Data ingestion stage for the NASA Near-Earth Objects (NEO) dataset."""
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/neo.csv")
OUTPUT_PATH = Path("data/ingested/neo.csv")

FEATURE_COLUMNS = [
    "est_diameter_min",
    "est_diameter_max",
    "relative_velocity",
    "miss_distance",
    "absolute_magnitude",
]
TARGET = "hazardous"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET]


def _normalize_target(series: pd.Series) -> pd.Series:
    """Convert boolean or string hazardous labels into binary integers (0/1)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
    )
    if mapped.isna().any():
        bad_values = sorted(series[mapped.isna()].astype(str).unique().tolist())
        raise ValueError(f"Unrecognized target values in '{TARGET}': {bad_values}")
    return mapped.astype(int)


def main() -> None:
    """Validate raw NEO CSV, drop identifier/constant columns, and save ingested data."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put neo.csv at this location."
        )

    data = pd.read_csv(RAW_PATH)

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Keep only predictive physical measurements and the target.
    # 'id' and 'name' are unique identifiers; 'orbiting_body' ("Earth") and
    # 'sentry_object' (False) are single-value constants in this dataset.
    data = data[REQUIRED_COLUMNS].copy()
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    data[TARGET] = _normalize_target(data[TARGET])

    if data.empty:
        raise ValueError("The input dataset is empty.")
    if data[TARGET].nunique() != 2:
        raise ValueError(f"Target '{TARGET}' must contain 2 classes, found {data[TARGET].nunique()}.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]:,} rows, {data.shape[1]} columns")
    print(f"Target distribution: {data[TARGET].value_counts().to_dict()}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
