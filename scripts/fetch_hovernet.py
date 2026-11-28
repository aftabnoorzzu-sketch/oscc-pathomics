"""Fetch upstream OED HoVer-Net+ initialization weights (not the OSCC study model)."""

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="work/weights")
    a = p.parse_args()
    from tiatoolbox.models.architecture import fetch_pretrained_weights

    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(fetch_pretrained_weights("hovernetplus-oed", save_path=a.out))
    print(
        "Upstream OED model: 3 nuclear labels (background/other/epithelial), 5 layer labels."
    )
    print(
        "It must be adapted with OSCC morphology annotations; cannot establish four-category labels as-is."
    )


if __name__ == "__main__":
    main()
