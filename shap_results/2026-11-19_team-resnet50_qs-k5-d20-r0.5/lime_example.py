from pathlib import Path
import hashlib, json
import numpy as np
from PIL import Image
from lime.lime_image import LimeImageExplainer

def load_shared(folder, image_id):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    rec = next(r for r in meta["files"] if r["image_id"] == image_id)
    for name, digest in [(rec["rgb_file"], rec["rgb_sha256"]), (rec["mask_file"], rec["mask_sha256"])]:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the shared export")
    return np.array(Image.open(folder / rec["rgb_file"]).convert("RGB")), np.load(folder / rec["mask_file"])

def explain(folder, image_id, predict_fn):
    # predict_fn from src.lime.predictor.make_predict_fn(model, device, transform)
    rgb, regions = load_shared(folder, image_id)
    return LimeImageExplainer(random_state=42).explain_instance(
        rgb, predict_fn, labels=tuple(range(7)), top_labels=None, hide_color=0,
        segmentation_fn=lambda image: regions, num_samples=1000)

def agreement_with_shap(folder, image_id, explanation, class_names, top_n=10):
    # Compare LIME coefficients with the SHAP scores on the same superpixels, per class.
    import pandas as pd
    shap = pd.read_csv(Path(folder) / "native_region_scores_pp.csv.gz")
    shap = shap[shap.image_id == image_id]
    rows = []
    for k, name in enumerate(class_names):
        lime = pd.Series(dict(explanation.local_exp[k]), name="LIME")
        part = shap[shap["class"] == name.upper()].set_index("region_id").join(lime).fillna({"LIME": 0.0})
        for method in ["KernelSHAP", "Permutation SHAP", "Occlusion"]:
            a, b = part[method].to_numpy(), part["LIME"].to_numpy()
            ta, tb = set(np.argsort(-a)[:top_n]), set(np.argsort(-b)[:top_n])
            rows.append(dict(image_id=image_id, cls=name, method=method,
                             spearman=part[method].corr(part["LIME"], method="spearman"),
                             top10_jaccard=len(ta & tb) / len(ta | tb)))
    return pd.DataFrame(rows)

# Load the saved maps. Recomputing them on another platform can move a few boundary pixels
# (we measured 388 of 9.45 million pixels between Windows and Linux).
