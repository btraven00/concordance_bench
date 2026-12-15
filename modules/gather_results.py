#!/usr/bin/env python3
"""Every clustering of a run in one dataframe: accuracy, stability across seeds, cost.

The `results` gather stage (benchmark-oracle.yaml): ob 0.8 passes --from-files, the gather's
lineage.json, whose members list every clusters_tsv (older runtimes: --clusters_tsv paths).
Each clustering's truth file is the input node's, up its own path. One row per clustering, written to results.tsv:

  dataset, pca, knn, cluster, pipeline         the lineage (analysis/load.py)
  knn_weights                                  the kNN module's --connectivities (native when not set);
                                               part of the pipeline's name when set: nn_x:snn
  pca_scale                                    the PCA module's --scale; "true" adds :scaled to its name
  pca_seed, knn_seed, seed                     random_seed of the three jobs (seed: the clustering's)
  clusters                                     clusters found
  resolution, probes                           what the oracle search settled on and how many Leiden
                                               runs it took (from the job's log; empty without one)
  ari_truth, nvi_truth                         against the labels (`truths`); nvi_truth = 1 - NVI
  bari_truth                                   balanced ARI: every label weighs the same (docs/metrics.md)
  homogeneity, completeness
  stability                                    mean ARI with the pipeline's other runs (any seed differing)
  stability_leiden                             mean ARI with the other Leiden seeds on the same graph
  pca_s, knn_s, cluster_s, wall_s              wall time of the three jobs and their sum
  pca_rss_mb, knn_rss_mb, cluster_rss_mb       peak host memory of each job
  peak_rss_mb                                  the largest of the three
  peak_gpu_mb                                  largest peak GPU memory among the jobs with a denet trace
  cost_source                                  where each job's time and memory come from, pca/knn/cluster
  cost_gb_s                                    peak GB x wall_s (one answer of the pipeline)

Metrics are analysis/concordance.py's. Time and memory are analysis/resources.py's: the job's
denet trace (the -prof entrypoints: sampled throughout, GPU memory included) when it has one,
else Snakemake's performance.txt (wall time exact, peak memory a lower bound on long jobs: it
samples sparsely). cost_source says which, e.g. denet/denet/snakemake.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import homogeneity_completeness_v_measure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import concordance as cc  # noqa: E402
import load  # noqa: E402
import resources  # noqa: E402


def job_cost(node_dir, cache={}):
    """(wall seconds, peak RSS in MB, peak GPU MB or nan, source) of the job that wrote node_dir."""
    if node_dir not in cache:
        rec = resources.read_denet(resources.trace_path(node_dir))[1] or resources.read_performance(node_dir / "performance.txt")
        gpu = rec.get("gpu_mem_peak_mb")
        cache[node_dir] = (float(rec["s"]), float(rec["max_rss"]), np.nan if gpu is None else float(gpu), rec["source"])
    return cache[node_dir]


_FOUND = re.compile(r"resolution (\S+) gives \d+ clusters .*?, (\d+) ")


def search_of(node_dir):
    """(resolution, probes) from the cluster-with-oracle job's log, out/.logs/<rule>.log: the rule
    is the node's path with every non-word character as _. (nan, nan) without a log or the line.
    The -prof entrypoints run under denet, which drops the module's output: they write oracle.json."""
    if (node_dir / "oracle.json").exists():
        o = json.loads((node_dir / "oracle.json").read_text())
        return float(o["resolution"]), int(o["probes"])
    root = next((d for d in node_dir.parents if (d / "Snakefile").exists()), None)
    log = root / ".logs" / (re.sub(r"\W", "_", str(node_dir.relative_to(root))) + ".log") if root else None
    m = _FOUND.findall(log.read_text(errors="replace")) if log and log.exists() else []
    return (float(m[-1][0]), int(m[-1][1])) if m else (np.nan, np.nan)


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
        wall, rss = sum(c[0] for c in cost), np.nanmax([c[1] for c in cost])
        gpu = [c[2] for c in cost if np.isfinite(c[2])]
        resolution, probes = search_of(p.parent)
        weights = dict(knn.settings).get("connectivities")
        scale = dict(pca.settings).get("scale")
        rows.append({
            "dataset": data.module, "pca": pca.module, "knn": knn.module, "cluster": clu.module,
            "knn_weights": weights or "native",
            "pca_scale": scale,
            "pipeline": " > ".join((pca.module + (":scaled" if scale == "true" else ""),
                                    knn.module + (f":{weights}" if weights else ""), clu.module)),
            "pca_seed": dict(pca.seeds).get("random_seed"), "knn_seed": dict(knn.seeds).get("random_seed"),
            "seed": dict(clu.seeds).get("random_seed"), "clusters": int(c.max()) + 1,
            "resolution": resolution, "probes": probes,
            "ari_truth": cc.ari(tc, c), "bari_truth": cc.bari(tc, c), "nvi_truth": cc.nvi(tc, c), "homogeneity": h, "completeness": comp,
            "stability": np.nan, "stability_leiden": np.nan,
            "pca_s": cost[0][0], "knn_s": cost[1][0], "cluster_s": cost[2][0], "wall_s": wall,
            "pca_rss_mb": cost[0][1], "knn_rss_mb": cost[1][1], "cluster_rss_mb": cost[2][1], "peak_rss_mb": rss,
            "peak_gpu_mb": max(gpu) if gpu else np.nan, "cost_source": "/".join(c[3] for c in cost),
            "cost_gb_s": rss / 1024 * wall,
        })
        codes.append(c)
    df = pd.DataFrame(rows)
    for _, idx in df.groupby(["dataset", "pipeline"]).groups.items():
        same_graph = df.loc[idx, ["pca_seed", "knn_seed"]].astype(str).agg(" ".join, axis=1)
        for i in idx:
            others = {j: cc.ari(codes[i], codes[j]) for j in idx if j != i}
            leiden = [a for j, a in others.items() if same_graph[j] == same_graph[i]]
            df.loc[i, "stability"] = np.mean(list(others.values())) if others else np.nan
            df.loc[i, "stability_leiden"] = np.mean(leiden) if leiden else np.nan
    return df.sort_values(["dataset", "pipeline", "pca_seed", "knn_seed", "seed"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-files", type=Path, help="the gather manifest (lineage.json)")
    g.add_argument("--clusters_tsv", type=Path, nargs="+")
    p.add_argument("--output", dest="outputs", action="append", default=[], metavar="ID=PATH")
    args = p.parse_args()
    out = Path(dict(s.split("=", 1) for s in args.outputs).get("results_tsv", args.output_dir / "results.tsv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = args.clusters_tsv or [m["files"]["clusters_tsv"] for m in json.loads(args.from_files.read_text())["members"]]
    df = gather(paths)
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} clusterings, {df['pipeline'].nunique()} pipelines -> {out}")


if __name__ == "__main__":
    main()
