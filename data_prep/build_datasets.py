"""Build the ten growth-phenotype datasets from the Yeast Phenome compendium.

Inputs (Yeast Phenome, release 2022-10-25):
  yp_matrix_z_haphom_20221025.txt   genes x screens, mode-relative z-scores
  yp_screens_haphom_20221025.txt    screen metadata (phenotype, paper, ...)

Outputs:
  <out>/genes.json                  the 4,554 genes (row order of the matrix)
  <out>/datasets/<name>.npy         (4554, K) float32, NaN = not measured

A screen is kept when its phenotype contains "growth" and it has at least 100 measured genes;
the screens of each dataset are those of its source publication.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

PAPERS = {
    "vieitez2021": "Vieitez C~Beltrao P, 2021 - 34663920",
    "parsons2006": "Parsons AB~Boone C, 2006 - 16901791",
    "ericson2008": "Ericson E~Nislow C, 2008 - 18688276",
    "wong2018": "Wong BG~Khalil AS, 2018 - 29889214",
    "galardini2019": "Galardini M~Beltrao P, 2019 - 31885205",
    "daviskaplan2004": "Davis-Kaplan SR~Kaplan J, 2004 - 14594803",
    "brown2006": "Brown JA~Brown JM, 2006 - 16738548",
    "berry2011": "Berry DB~Gasch AP, 2011 - 22102822",
    "leew2005": "Lee W~Giaever G, 2005 - 16121259",
    "guan2020": "Guan M~Zhang X, 2020 - 32919014",
}
MIN_MEASURED = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", required=True, help="yp_matrix_z_haphom_20221025.txt")
    ap.add_argument("--screens", required=True, help="yp_screens_haphom_20221025.txt")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    df = pd.read_csv(a.matrix, sep="\t", index_col=0)
    df.columns = df.columns.astype(str)
    genes = df.index.tolist()
    meta = pd.read_csv(a.screens, sep="\t")
    meta["id"] = meta["id"].astype(str)
    growth_ids = [c for c in meta.loc[meta["phenotype"].str.contains("growth", case=False, na=False), "id"]
                  if c in df.columns]
    Y = df[growth_ids].values.astype(np.float32)
    keep = np.where((~np.isnan(Y)).sum(0) >= MIN_MEASURED)[0]
    paper_of = meta.set_index("id")["paper"]
    papers = np.array([paper_of.get(growth_ids[c], "?") for c in keep])

    os.makedirs(os.path.join(a.out, "datasets"), exist_ok=True)
    json.dump(genes, open(os.path.join(a.out, "genes.json"), "w"))
    for name, paper in PAPERS.items():
        cols = keep[papers == paper]
        assert len(cols) > 0, f"no screens for {paper}"
        np.save(os.path.join(a.out, "datasets", f"{name}.npy"), Y[:, cols])
        print(f"{name}: {len(cols)} conditions, {int((~np.isnan(Y[:, cols])).sum())} measured entries")


if __name__ == "__main__":
    main()
