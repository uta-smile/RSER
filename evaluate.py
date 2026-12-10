"""Summarize finished runs against MSE.

Reads every <results>/*/metrics.json, pairs each run with the default-configuration MSE run of
the same dataset, seed, backbone, representation and label contamination, and prints one row per
(backbone, representation, objective, configuration), where the configuration lists the
hyperparameters that differ from their defaults:

  - regional and overall MAE change (%) relative to MSE, computed per dataset and seed, averaged
    over seeds within each dataset and then over datasets (mean ± SD across the dataset means);
  - NID reduction (%) relative to MSE, computed the same way;
  - absolute NID, R^2 and Spearman correlation (mean ± SD across the dataset means);
  - Few W/T/L: number of datasets where the five-seed mean few-shot MAE is lower than, equal to,
    or higher than that of MSE.

Example:
    python evaluate.py --results results --out summary.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

GROUP = ["backbone", "embedding", "objective", "config"]
PAIR = ["dataset", "seed", "backbone", "embedding", "contamination"]


def summarize(df):
    # reference: MSE whose only non-default setting is the label contamination
    is_ref = (df.objective == "mse") & (df.config == df.contamination.map(lambda c: f"contamination{c:g}" if c else ""))
    ref = df[is_ref].set_index(PAIR)
    rows = []
    for key, g in df[~is_ref].groupby(GROUP, sort=False):
        j = g.set_index(PAIR).join(ref, rsuffix="_mse", how="inner")
        if j.empty:
            continue
        per = pd.DataFrame(index=j.index)
        for r in ("many", "medium", "few", "overall"):
            per[f"{r}_change"] = (j[f"MAE_{r}"] / j[f"MAE_{r}_mse"] - 1) * 100
        per["NID_reduction"] = (j["NID_mse"] - j["NID"]) / j["NID_mse"] * 100
        for c in ("NID", "R2", "Spearman"):
            per[c] = j[c]
        ds = per.groupby(level="dataset").mean()
        row = dict(zip(GROUP, key), n_datasets=len(ds), n_runs=len(j))
        for c in ds.columns:
            row[c] = ds[c].mean()
            row[f"{c}_sd"] = ds[c].std(ddof=1)
        few = j.groupby(level="dataset")[["MAE_few", "MAE_few_mse"]].mean()
        row["few_WTL"] = (f"{int((few.MAE_few < few.MAE_few_mse).sum())}/"
                          f"{int((few.MAE_few == few.MAE_few_mse).sum())}/"
                          f"{int((few.MAE_few > few.MAE_few_mse).sum())}")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="optional CSV with all columns")
    a = ap.parse_args()

    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.results, "*", "metrics.json")))]
    if not recs:
        raise SystemExit(f"no metrics.json under {a.results}")
    df = pd.DataFrame(recs)
    df["config"] = df["config"].fillna("")
    key = PAIR + ["objective", "config"]
    dup = df[df.duplicated(key, keep=False)]
    if len(dup):
        raise SystemExit("several runs with the same settings were found (results merged from several "
                         "directories?):\n" + dup[key].drop_duplicates().to_string(index=False))
    s = summarize(df)
    if a.out:
        s.to_csv(a.out, index=False)
    show = s[GROUP + ["n_datasets"]].copy()
    for c in ("few_change", "overall_change", "NID_reduction"):
        show[c] = [f"{m:+.2f} ± {d:.2f}" for m, d in zip(s[c], s[f"{c}_sd"])]
    show["NID"] = [f"{m:.3f} ± {d:.3f}" for m, d in zip(s["NID"], s["NID_sd"])]
    show["few_WTL"] = s["few_WTL"]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
