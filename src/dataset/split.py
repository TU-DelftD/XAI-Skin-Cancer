from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold



BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
METADATA_PATH = DATA_DIR / "metadata.csv"

OUTPUT_DIR = DATA_DIR / "splits"
SEED = 42

CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]


def load_metadata():
    print("\n===== METADATA VALIDATION =====")

    df = pd.read_csv(METADATA_PATH)

    required = ["image", "lesion_id"] + CLASSES

    if not set(required).issubset(df.columns):
        raise ValueError("Missing required columns!")

    if df[required].isna().any().any():
        raise ValueError("Missing metadata values!")

    if not df["image"].is_unique:
        raise ValueError("Duplicate image IDs detected!")

    labels = df[CLASSES].to_numpy(dtype=float)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid one-hot labels!")

    if not (labels.sum(axis=1) == 1).all():
        raise ValueError("Invalid class assignments!")

    df["label"] = labels.argmax(axis=1)

    df["class_name"] = [
        CLASSES[label] for label in df["label"]
    ]

    print(f"Images: {len(df)}")
    print(f"Unique image IDs: {df['image'].nunique()}")
    print(f"Unique lesions: {df['lesion_id'].nunique()}")

    label_counts = df.groupby("lesion_id")["label"].nunique()

    inconsistent = label_counts[label_counts > 1]

    if not inconsistent.empty:
        raise ValueError(
            f"{len(inconsistent)} lesions have conflicting labels!"
        )

    multi_image = (
        df.groupby("lesion_id").size().gt(1).sum()
    )

    print(f"Lesions with multiple images: {multi_image}")

    return df.reset_index(drop=True)



def file_hash(path):
    sha = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)

    return sha.hexdigest()


def check_image_duplicates(df):
    print("\n===== IMAGE DUPLICATE CHECK =====")

    hashes = defaultdict(list)

    for row in df.itertuples():
        path = IMAGES_DIR / f"{row.image}.jpg"

        if not path.exists():
            raise FileNotFoundError(path)

        digest = file_hash(path)

        hashes[digest].append(
            (row.image, row.lesion_id)
        )

    duplicate_groups = [
        entries for entries in hashes.values()
        if len(entries) > 1
    ]

    print(f"Exact duplicate groups: {len(duplicate_groups)}")

    cross_lesion_duplicates = []

    for group in duplicate_groups:
        lesion_ids = {lesion_id for _, lesion_id in group}

        if len(lesion_ids) > 1:
            cross_lesion_duplicates.append(group)

    print(
        "Duplicate groups with different lesion IDs:",
        len(cross_lesion_duplicates)
    )

    if cross_lesion_duplicates:
        for group in cross_lesion_duplicates[:10]:
            print("Suspicious:", group)

        raise ValueError(
            "Exact duplicates across different lesion IDs detected! "
            "Review these groups before splitting."
        )

    print("Exact duplicate check passed!")



def split_dataset(df):
    print("\n===== DATASET SPLITTING =====")

    splitter = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=SEED
    )

    folds = list(
        splitter.split(
            X=df["image"],
            y=df["label"],
            groups=df["lesion_id"]
        )
    )


    fold_ids = np.full(len(df), -1, dtype=int)

    for fold, (_, indices) in enumerate(folds):
        fold_ids[indices] = fold

    assert (fold_ids >= 0).all()

    df = df.copy()
    df["fold"] = fold_ids

    train_df = df[~df["fold"].isin([0, 1])].copy()
    val_df = df[df["fold"] == 0].copy()
    test_df = df[df["fold"] == 1].copy()

    return train_df, val_df, test_df




def verify_splits(train, val, test, original):
    print("\n===== DATA LEAKAGE CHECK =====")

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

   
    combined = pd.concat(splits.values())

    assert len(combined) == len(original)
    assert combined["image"].is_unique

    print("Image overlap: NONE")


    for name_a, name_b in combinations(splits.keys(), 2):

        groups_a = set(splits[name_a]["lesion_id"])
        groups_b = set(splits[name_b]["lesion_id"])

        overlap = groups_a.intersection(groups_b)

        print(
            f"{name_a} vs {name_b}: "
            f"{len(overlap)} overlapping lesions"
        )

        assert len(overlap) == 0

    print("\nGroup leakage check passed!")



def print_distribution(train, val, test):
    print("\n===== SPLIT DISTRIBUTION =====")

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    total = sum(len(part) for part in splits.values())

    for name, part in splits.items():
        percentage = len(part) / total * 100

        print(
            f"{name.upper()}: "
            f"{len(part)} images ({percentage:.2f}%)"
        )

    table = pd.DataFrame({
        name: part["class_name"]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
        for name, part in splits.items()
    })

    print("\nClass counts:")
    print(table)

    percentages = table.div(
        pd.Series({
            name: len(part)
            for name, part in splits.items()
        }),
        axis="columns"
    ) * 100

    print("\nClass percentages:")
    print(percentages.round(2))

    if (table == 0).any().any():
        raise ValueError("A split is missing at least one class!")

    return table



def save_splits(train, val, test):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, df in [
        ("train", train),
        ("val", val),
        ("test", test)
    ]:
        df.drop(columns=["fold"]).to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

    print(f"\nSaved splits to: {OUTPUT_DIR}")



def main():
    df = load_metadata()

    check_image_duplicates(df)

    train, val, test = split_dataset(df)

    verify_splits(train, val, test, df)

    print_distribution(train, val, test)

    save_splits(train, val, test)

    print("\nDataset splitting completed!")


if __name__ == "__main__":
    main()