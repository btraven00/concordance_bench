#!/usr/bin/env python3
"""Every clustering of a run in one dataframe: accuracy, stability across seeds, cost.

The `results` gather stage (benchmark-oracle.yaml): ob passes every clusters_tsv; each one's
truth file is the input node's, up its own path. One row per clustering, written to results.tsv:

  dataset, pca, knn, cluster, pipeline, seed   the lineage (analysis/load.py)
  clusters                                     clusters found
  ari_truth, nvi_truth                         against the labels (`truths`); nvi_truth = 1 - NVI
  homogeneity, completeness
  stability                                    mean ARI with the pipeline's other cluster seeds
  pca_s, knn_s, cluster_s, wall_s              wall time of the three jobs and their sum
  peak_rss_mb                                  largest of the three jobs' peak memory
  cost_gb_s                                    peak GB x wall_s (one answer of the pipeline)

Metrics are analysis/concordance.py's. Cost is Snakemake's performance.txt for all three jobs
(the cluster-with-oracle entrypoints have no denet trace, and one source keeps the stages
comparable): wall time is exact, peak memory a lower bound on long jobs (sparse sampling).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import homogeneity_completeness_v_measure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import concordance as cc  # noqa: E402
import load  # noqa: E402


def job_cost(node_dir, cache={}):
    """(wall seconds, peak RSS in MB) of the job that wrote node_dir."""
    if node_dir not in cache:
        r = pd.read_csv(node_dir / "performance.txt", sep="\t").iloc[-1]
        cache[node_dir] = (float(r["s"]), float(pd.to_numeric(r["max_rss"], errors="coerce")))
    return cache[node_dir]


def truth_of(input_dir, cache={}):
    """The labels written by the input node (ob nests every node inside its parent's directory)."""
    if input_dir not in cache:
        (f,) = input_dir.glob("*" + load.OUTPUTS["rawdata_clusters_truth"])
        cache[input_dir] = cc.read_truth(f)["truths"]
    return cache[input_dir]


def gather(cluster_paths):
    rows, codes = [], []
    for p in map(Path, cluster_paths):
        data, _, pca, knn, clu = load.lineage(p)
        truth = truth_of(p.parents[3])
        lab = cc.read_clusters(p).reindex(truth.index)
        if lab.isna().any():
            raise ValueError(f"cells missing from {p} relative to the truth file")
        tc, c = cc.codes(truth), cc.codes(lab)
        h, comp, _ = homogeneity_completeness_v_measure(tc, c)
        cost = [job_cost(d) for d in (p.parents[2], p.parents[1], p.parents[0])]  # pca, knn, cluster
        wall, rss = sum(s for s, _ in cost), np.nanmax([m for _, m in cost])
        rows.append({
            "dataset": data.module, "pca": pca.module, "knn": knn.module, "cluster": clu.module,
            "pipeline": " > ".join((pca.module, knn.module, clu.module)),
            "seed": dict(clu.seeds).get("random_seed"), "clusters": int(c.max()) + 1,
            "ari_truth": cc.ari(tc, c), "nvi_truth": cc.nvi(tc, c), "homogeneity": h, "completeness": comp,
            "stability": np.nan,
            "pca_s": cost[0][0], "knn_s": cost[1][0], "cluster_s": cost[2][0], "wall_s": wall,
            "peak_rss_mb": rss, "cost_gb_s": rss / 1024 * wall,
        })
        codes.append(c)
    df = pd.DataFrame(rows)
    for _, idx in df.groupby(["dataset", "pipeline"]).groups.items():
        for i in idx:
            others = [cc.ari(codes[i], codes[j]) for j in idx if j != i]
            df.loc[i, "stability"] = np.mean(others) if others else np.nan
    return df.sort_values(["dataset", "pipeline", "seed"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--clusters_tsv", type=Path, nargs="+", required=True)
    p.add_argument("--output", dest="outputs", action="append", default=[], metavar="ID=PATH")
    args = p.parse_args()
    out = Path(dict(s.split("=", 1) for s in args.outputs).get("results_tsv", args.output_dir / "results.tsv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df = gather(args.clusters_tsv)
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} clusterings, {df['pipeline'].nunique()} pipelines -> {out}")


if __name__ == "__main__":
    main()
