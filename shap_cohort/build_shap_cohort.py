"""Build the frozen image list for the SHAP / LIME comparison.

Selection rules (all images come from the Dataset B test split):

* BCC and MEL (classes the team ResNet-50 most often confuses with NV): the
  first five distinct lesions of each class, in file order, from
  ``Cancer_Misclassified_As_Mole.csv``. A second photo of a lesion that is
  already selected is skipped, so the five images are independent lesions.
* AKIEC, BKL, DF, VASC and NV (no confusion list yet): five test images per
  class, one per lesion. Histopathology-confirmed images are preferred
  (``dx_type == "histo"``); other confirmation types only fill the gap when a
  class has fewer than five histo lesions. Candidates are ranked by
  ``sha256(f"{SEED}:{image_id}")``, which is reproducible on any machine and
  independent of pandas or NumPy random generators.

Run from anywhere:

    python build_shap_cohort.py --dataset-b dataset_B.csv \
        --misclassified Cancer_Misclassified_As_Mole.csv --output shap_cohort.csv
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

SEED = 42
PER_CLASS = 5
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CONFUSED = ["bcc", "mel"]  # true classes listed in the misclassification CSV


def rank_key(image_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{image_id}".encode()).hexdigest()


def first_distinct_lesions(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    return frame.drop_duplicates("lesion_id", keep="first").head(n)


def build(dataset_b: Path, misclassified: Path) -> pd.DataFrame:
    split = pd.read_csv(dataset_b, dtype=str)
    errors = pd.read_csv(misclassified, dtype=str)
    if set(CLASSES) != set(split.label):
        raise ValueError("dataset_B.csv does not contain the seven HAM10000 classes")
    check = errors.merge(split[["image_id", "label", "split", "lesion_id"]], on="image_id", how="left")
    if (check.true_label != check.label).any() or (check.split_x != check.split_y).any():
        raise ValueError("Misclassification CSV disagrees with dataset_B.csv labels or splits")

    rows = []
    test_errors = errors[errors.split == "test"]
    for cls in CONFUSED:
        chosen = first_distinct_lesions(test_errors[test_errors.true_label == cls], PER_CLASS)
        if len(chosen) < PER_CLASS:
            raise ValueError(f"Fewer than {PER_CLASS} distinct {cls} lesions in the error list")
        for rank, r in enumerate(chosen.itertuples(index=False), 1):
            rows.append(dict(image_id=r.image_id, lesion_id=r.lesion_id, diagnosis=cls.upper(),
                             group=f"{cls.upper()}_misclassified_as_NV", team_prediction=r.pred_label.upper(),
                             rank=rank, rule="first distinct lesions in Cancer_Misclassified_As_Mole.csv"))

    test = split[(split.split == "test") & ~split.image_id.isin(errors.image_id)].copy()
    test["key"] = test.image_id.map(rank_key)
    test["histo"] = test.dx_type.eq("histo")
    for cls in [c for c in CLASSES if c not in CONFUSED]:
        pool = test[test.label == cls].sort_values(["histo", "key"], ascending=[False, True])
        chosen = pool.drop_duplicates("lesion_id", keep="first").head(PER_CLASS)
        if len(chosen) < PER_CLASS:
            raise ValueError(f"Fewer than {PER_CLASS} distinct {cls} lesions in the test split")
        for rank, r in enumerate(chosen.itertuples(index=False), 1):
            rows.append(dict(image_id=r.image_id, lesion_id=r.lesion_id, diagnosis=cls.upper(),
                             group=f"{cls.upper()}_reference", team_prediction="",
                             rank=rank, rule=f"histo first, then sha256('{SEED}:'+image_id), one image per lesion"))

    cohort = pd.DataFrame(rows).merge(split[["image_id", "dx_type", "split"]], on="image_id", how="left")
    if not cohort.image_id.is_unique or not cohort.lesion_id.is_unique:
        raise AssertionError("Cohort must contain distinct images and lesions")
    order = {c.upper(): i for i, c in enumerate(CLASSES)}
    return cohort.sort_values(["diagnosis", "rank"], key=lambda s: s.map(order) if s.name == "diagnosis" else s)[
        ["image_id", "lesion_id", "diagnosis", "group", "team_prediction", "rank", "dx_type", "split", "rule"]
    ].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-b", type=Path, default=Path("dataset_B.csv"))
    parser.add_argument("--misclassified", type=Path, default=Path("Cancer_Misclassified_As_Mole.csv"))
    parser.add_argument("--output", type=Path, default=Path("shap_cohort.csv"))
    args = parser.parse_args()
    cohort = build(args.dataset_b, args.misclassified)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(args.output, index=False, lineterminator="\n")
    print(cohort.groupby("group", sort=False).size().to_string())
    print(f"Saved {len(cohort)} images to {args.output}")
