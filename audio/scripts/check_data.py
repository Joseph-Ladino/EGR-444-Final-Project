from pathlib import Path
import pandas as pd

DATA_CSV = Path("data/tcn_training_data.csv")
REQUIRED_COLS = {"text", "label"}

def validate_dataset(csv_path: Path) -> None:
    """Check outline, missing values, phrase uniqueness, class balance, and NONE scope."""
    df = pd.read_csv(csv_path)

    # Fail if expected columns are missing
    missing = REQUIRED_COLS - set(df.columns)
    assert not missing, f"{csv_path.name} is missing columns: {sorted(missing)}"

    # Check for null or blank rows before computing text/label stats
    nulls = df[["text", "label"]].isna().sum().to_dict()
    blank_text = (df["text"].fillna("").astype(str).str.strip() == "").sum()
    df = df.dropna(subset=["text", "label"])
    raw_texts = df["text"].astype(str)
    norm_texts = raw_texts.str.strip().str.lower()
    dup_count = len(df) - norm_texts.nunique()

    print("\nDataset Overview:")
    print(f"Rows: {len(df)}")
    print(f"Nulls: {nulls}")
    print(f"Blank text: {blank_text}")
    print(f"Unique raw: {raw_texts.nunique()}")
    print(f"Unique norm: {norm_texts.nunique()}")
    print(f"Exact duplicates: {dup_count}")

    # Inspect class distribution
    print("\nClass Distribution:")
    print(df["label"].value_counts().to_string())

    # Check NONE fallback share and sample phrases
    none_texts = raw_texts[df["label"] == "NONE"]
    print("\nNONE Class Check:")
    print(f"NONE: {len(none_texts)} ({len(none_texts) / len(df):.1%})")
    if not none_texts.empty:
        samples = none_texts.sample(min(5, len(none_texts)), random_state=42).tolist()
        print("Samples:", samples)

if __name__ == "__main__":
    validate_dataset(DATA_CSV)