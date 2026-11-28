"""Cell-level agreement with morphology reference labels (not immunophenotype validation)."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from oscc.nuclei import load_model
from oscc.tiling import normalize_rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("annotations", "patients", "weights", "normalization", "classes", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--num-types", type=int, required=True)
    p.add_argument("--num-layers", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", choices=["development", "test"], required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # classes JSON maps integer type ID to names for evaluated non-background categories.
    classes = {int(k): v for k, v in json.loads(Path(a.classes).read_text()).items()}
    if not classes or min(classes) < 0 or max(classes) >= a.num_types:
        raise ValueError("Invalid class IDs")
    table = pd.read_csv(a.annotations)
    patients = pd.read_csv(a.patients)
    target = set(patients.loc[patients.split == a.split, "patient_id"])
    if not set(table.patient_id).issubset(target):
        raise ValueError("Annotations outside selected cohort")
    ref = json.loads(Path(a.normalization).read_text())
    model = load_model(a.weights, a.num_types, a.num_layers, a.device).eval()
    labels = []
    probs = []
    with torch.no_grad():
        for r in table.itertuples():
            rgb = normalize_rgb(np.asarray(Image.open(r.image).convert("RGB")), ref)
            inst = np.load(r.instance_mask)
            typ = np.load(r.type_mask)
            if (
                rgb.shape != (256, 256, 3)
                or inst.shape != (256, 256)
                or typ.shape != (256, 256)
            ):
                raise ValueError("Expected 256x256 annotation")
            im = (
                torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to(a.device)
            )
            logits = model(im)["tp"][0].softmax(dim=0).cpu().numpy()
            h, w = logits.shape[1:]
            y = (256 - h) // 2
            x = (256 - w) // 2
            inst = inst[y : y + h, x : x + w]
            typ = typ[y : y + h, x : x + w]
            for iid in np.unique(inst):
                if iid == 0:
                    continue
                mask = inst == iid
                # Ignore truncated nuclei at valid output boundary.
                if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                    continue
                vals, counts = np.unique(typ[mask], return_counts=True)
                lab = int(vals[counts.argmax()])
                if lab not in classes:
                    continue
                labels.append(lab)
                probs.append(logits[:, mask].mean(1))
    if not labels:
        raise ValueError("No evaluated cells")
    y = np.asarray(labels)
    pr = np.asarray(probs)
    ids = list(classes)
    # For reported evaluated classes, predict among those classes only.
    pred = np.asarray(ids)[pr[:, ids].argmax(1)]
    report = classification_report(
        y,
        pred,
        labels=ids,
        target_names=list(classes.values()),
        output_dict=True,
        zero_division=0,
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    aucs = {}
    for c in ids:
        b = (y == c).astype(int)
        if len(np.unique(b)) < 2:
            aucs[classes[c]] = None
            continue
        f, t, _ = roc_curve(b, pr[:, c])
        score = roc_auc_score(b, pr[:, c])
        aucs[classes[c]] = float(score)
        ax.plot(f, t, label=f"{classes[c]} ({score:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=300)
    plt.close(fig)
    cm = confusion_matrix(y, pred, labels=ids, normalize="true")
    pd.DataFrame(
        cm, index=list(classes.values()), columns=list(classes.values())
    ).to_csv(out / "confusion.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ids)), list(classes.values()), rotation=40, ha="right")
    ax.set_yticks(range(len(ids)), list(classes.values()))
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=300)
    plt.close(fig)
    (out / "cell_metrics.json").write_text(
        json.dumps(
            {
                "n_cells": len(y),
                "conditional_on_reference_nucleus_masks": True,
                "classification": report,
                "auc": aucs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
