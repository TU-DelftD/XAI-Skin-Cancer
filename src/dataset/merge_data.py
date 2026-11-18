from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

labels = pd.read_csv(DATA_DIR / "GroundTruth.csv")
metadata = pd.read_csv(DATA_DIR / "LesionGroupings.csv")

print("Labels:", labels.shape)
print("Metadata:", metadata.shape)


df = labels.merge(
    metadata[["image", "lesion_id"]],
    on="image",
    how="left",
    validate="one_to_one"
)

missing = df["lesion_id"].isna().sum()

print("Missing lesion IDs:", missing)
print("Unique lesions:", df["lesion_id"].nunique())

if missing > 0:
    raise ValueError("Some images have no lesion_id!")

# Save
output = DATA_DIR / "metadata.csv"
df.to_csv(output, index=False)

print(f"Saved: {output}")