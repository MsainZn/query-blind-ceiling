"""Shares of the AP@k (and other) gains kept under query permutation, with the exact expected random ranking.
usage: python figures/perm_exact.py <repo root> [--seeded]   (--seeded uses the seeded random list of E1 instead of the exact expectation)"""
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]) / "results"
seeded = "--seeded" in sys.argv
pm = pd.read_csv(sorted(root.glob("e6/permutation_*/permutation_models.csv"))[-1])
po = pd.read_csv(sorted(root.glob("e7/review_*/perm_oracle.csv"))[-1])
po = po.assign(kind="oracle")
rx = None if seeded else pd.read_csv(sorted(root.glob("e7/review_*/random_exact.csv"))[-1])
rows = pd.concat([pm[["dataset", "rule", "ranker", "kind", "protocol", "metric", "true", "perm_mean", "random"]],
                  po[["dataset", "rule", "ranker", "kind", "protocol", "metric", "true", "perm_mean", "random"]]])
rows = rows[(rows.protocol == "micro") & rows.metric.isin(["P@10", "AP@10", "AP@100", "NDCG@100"])].copy()
if rx is not None:
    ex = rx[["dataset", "rule", "protocol", "metric", "random_expected"]]
    rows = rows.merge(ex, on=["dataset", "rule", "protocol", "metric"], how="left", validate="many_to_one")
    rows["rand"] = rows["random_expected"]
else:
    rows["rand"] = rows["random"]
rows["keeps"] = (rows.perm_mean - rows.rand) / (rows.true - rows.rand)
out = rows[rows.ranker.isin(["perfect_matcher", "head", "finetune"]) | rows.ranker.str.startswith("encoder.")]
pd.set_option("display.width", 200)
for met in ("P@10", "AP@100"):
    t = out[out.metric == met]
    piv = t.pivot_table(index="dataset", columns="ranker", values="keeps")
    enc = [c for c in piv.columns if c.startswith("encoder.")]
    piv["enc_min"], piv["enc_max"] = piv[enc].min(axis=1), piv[enc].max(axis=1)
    cols = [c for c in ("perfect_matcher", "finetune", "head", "enc_min", "enc_max") if c in piv]
    print(f"== {met} (micro): share of the gain kept under permutation, random = {'seeded list' if seeded else 'exact'}")
    print(piv[cols].round(4).to_string())
    if "finetune" in piv:
        d = (piv["finetune"] - piv["perfect_matcher"]).dropna()
        print("finetune - perfect matcher (points):", (100 * d).round(2).to_dict())
    d = (piv["head"] - piv["perfect_matcher"]).dropna()
    print("head - perfect matcher (points):", (100 * d).round(2).to_dict())
r = rows[(rows.metric == "AP@100") & (rows.ranker == "random")]
print("random AP@100 used:", r[["dataset", "rand"]].round(4).to_dict("records"))
