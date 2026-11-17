from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
MASKS_DIR = DATA_DIR / "masks"
LABELS_PATH = DATA_DIR / "GroundTruth.csv"

OUTPUT_DIR = BASE_DIR / "results" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC",
]



def load_dataset():
    print("\n===== LOADING DATASET =====")

    df = pd.read_csv(LABELS_PATH)

    print(f"Total records: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    required_columns = ["image"] + CLASSES

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return df



def validate_labels(df):
    print("\n===== LABEL VALIDATION =====")

    labels = df[CLASSES].apply(
        pd.to_numeric,
        errors="coerce"
    )


    valid_values = labels.isin([0, 1]).all(axis=1)
    valid_sum = labels.sum(axis=1).eq(1)

    valid_rows = valid_values & valid_sum

    invalid_count = (~valid_rows).sum()

    print(f"Valid labels: {valid_rows.sum()}")
    print(f"Invalid labels: {invalid_count}")

    if invalid_count > 0:
        print("\nInvalid rows:")
        print(df.loc[~valid_rows].head(10))

    df = df.copy()
    df["class_name"] = labels.idxmax(axis=1).where(valid_rows)

    class_mapping = {
        name: idx
        for idx, name in enumerate(CLASSES)
    }

    df["label"] = df["class_name"].map(class_mapping)

    return df, valid_rows



def analyze_classes(df):
    print("\n===== CLASS DISTRIBUTION =====")

    counts = df["class_name"].value_counts()
    counts = counts.reindex(CLASSES, fill_value=0)

    total = counts.sum()

    percentages = counts / total * 100

    distribution = pd.DataFrame({
        "Class": CLASSES,
        "Count": counts.values,
        "Percentage": percentages.values,
    })

    print(distribution.to_string(index=False))

    distribution.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    nonzero_counts = counts[counts > 0]

    if len(nonzero_counts) >= 2:
        imbalance_ratio = (
            nonzero_counts.max() / nonzero_counts.min()
        )

        print(f"\nImbalance Ratio: {imbalance_ratio:.2f}")

    return distribution


def validate_files(df):
    print("\n===== FILE VALIDATION =====")

    image_files = list(IMAGES_DIR.glob("*.jpg"))
    mask_files = list(MASKS_DIR.glob("*_segmentation.png"))

    image_ids = {
        file.stem
        for file in image_files
    }

    mask_ids = {
        file.name.removesuffix("_segmentation.png")
        for file in mask_files
    }

    label_ids = set(df["image"].dropna().astype(str))

    missing_images = label_ids - image_ids
    missing_masks = label_ids - mask_ids

    images_without_labels = image_ids - label_ids
    masks_without_labels = mask_ids - label_ids

    print(f"Images: {len(image_files)}")
    print(f"Masks: {len(mask_files)}")
    print(f"Unique label IDs: {len(label_ids)}")

    print(f"\nMissing images: {len(missing_images)}")
    print(f"Missing masks: {len(missing_masks)}")

    print(
        f"Images without labels: "
        f"{len(images_without_labels)}"
    )

    print(
        f"Masks without labels: "
        f"{len(masks_without_labels)}"
    )

    issues = []

    issue_groups = {
        "missing_image": missing_images,
        "missing_mask": missing_masks,
        "image_without_label": images_without_labels,
        "mask_without_label": masks_without_labels,
    }

    for issue_type, ids in issue_groups.items():
        for image_id in sorted(ids):
            issues.append({
                "image": image_id,
                "issue": issue_type,
            })

    pd.DataFrame(
        issues,
        columns=["image", "issue"]
    ).to_csv(
        OUTPUT_DIR / "file_issues.csv",
        index=False
    )

    return {
        "images": len(image_files),
        "masks": len(mask_files),
        "missing_images": len(missing_images),
        "missing_masks": len(missing_masks),
    }


# =========================
# 5. Check duplicates
# =========================

def check_duplicates(df):
    print("\n===== DUPLICATE CHECK =====")

    duplicates = df["image"].duplicated().sum()

    print(f"Duplicate image IDs: {duplicates}")

    if duplicates > 0:
        duplicate_rows = df[
            df["image"].duplicated(keep=False)
        ]

        duplicate_rows.to_csv(
            OUTPUT_DIR / "duplicates.csv",
            index=False
        )



def plot_distribution(distribution):
    print("\n===== GENERATING PLOTS =====")

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        distribution["Class"],
        distribution["Count"]
    )

    plt.title("HAM10000 - Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")

    plt.bar_label(bars)

    plt.tight_layout()

    output_path = OUTPUT_DIR / "class_distribution.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved plot: {output_path}")



def check_metadata(df):
    print("\n===== METADATA CHECK =====")

    if "lesion_id" in df.columns:
        print("lesion_id: AVAILABLE")

        print(
            "Unique lesions:",
            df["lesion_id"].nunique()
        )
    else:
        print("lesion_id: NOT AVAILABLE")
        print(
            "Group-based splitting requires "
            "additional metadata."
        )


# =========================
# Main
# =========================

def main():
    print("\nHAM10000 DATASET ANALYSIS")

    df = load_dataset()

    df, valid_rows = validate_labels(df)

    distribution = analyze_classes(df)

    file_stats = validate_files(df)

    check_duplicates(df)

    check_metadata(df)

    plot_distribution(distribution)

    df.to_csv(
        OUTPUT_DIR / "processed_labels.csv",
        index=False
    )

    print("\n===== SUMMARY =====")

    print(f"Total records: {len(df)}")
    print(f"Valid labels: {valid_rows.sum()}")
    print(f"Images: {file_stats['images']}")
    print(f"Masks: {file_stats['masks']}")
    print(f"Missing images: {file_stats['missing_images']}")
    print(f"Missing masks: {file_stats['missing_masks']}")

    print("\nAnalysis completed.")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()