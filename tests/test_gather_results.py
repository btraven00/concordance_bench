"""modules/gather_results.py on a tiny api-0.8 output tree."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "modules"))
import gather_results  # noqa: E402


def _node(parent, name, params, wall, rss):
    d = parent / name
    d.mkdir()
    (d / "parameters.json").write_text(json.dumps(params))
    (d / "performance.txt").write_text(f"s\tmax_rss\n{wall}\t{rss}\n")
    return d


def test_gather(tmp_path):
    (tmp_path / "Snakefile").write_text("")
    cells = [f"c{i}" for i in range(8)]
    truth = ["a"] * 4 + ["b"] * 4
    inp = _node(_node(tmp_path, "data.d.00000000", {}, 1, 10), "input.hao_input.00000000", {}, 1, 10)
    pd.DataFrame({"cell_id": cells, "truths": truth}).to_csv(inp / "hao_input.clusters_truth.tsv", sep="\t", index=False)
    knn = _node(_node(inp, "pca.pc_x.00000000", {"random_seed": 0}, 10, 2048), "knn.nn_x.00000000", {"random_seed": 0}, 20, 1024)
    paths = []
    # seed 0 recovers the labels; seed 1 moves one cell; rows written in another order than the truth
    for seed, labels in [(0, [1, 1, 1, 1, 2, 2, 2, 2]), (1, [1, 1, 1, 2, 2, 2, 2, 2])]:
        d = _node(knn, f"cluster.cl_x.0000000{seed}", {"n_clusters": 2, "random_seed": seed}, 30 + seed, 512)
        paths.append(d / "cl_x_clusters.tsv")
        pd.DataFrame({"cell_id": cells[::-1], "cluster": labels[::-1]}).to_csv(paths[-1], sep="\t", index=False)

    (tmp_path / ".logs").mkdir()
    (tmp_path / ".logs" / "data_d_00000000_input_hao_input_00000000_pca_pc_x_00000000_knn_nn_x_00000000_cluster_cl_x_00000000.log").write_text(
        "  resolution 1 -> 3 clusters\n  resolution 0.25 gives 2 clusters (target 2), 4 Leiden runs\n")

    df = gather_results.gather(paths)
    assert df.loc[0, "resolution"] == 0.25 and df.loc[0, "probes"] == 4 and pd.isna(df.loc[1, "resolution"])  # seed 1: no log
    assert list(df["seed"]) == [0, 1] and set(df["pipeline"]) == {"pc_x > nn_x > cl_x"}
    assert df.loc[0, "ari_truth"] == 1.0 and 0 < df.loc[1, "ari_truth"] < 1
    assert df.loc[0, "stability"] == df.loc[1, "stability"] == df.loc[1, "ari_truth"]  # 2 seeds: their one pair
    assert list(df["wall_s"]) == [60, 61] and list(df["peak_rss_mb"]) == [2048, 2048]
    assert df.loc[0, "cost_gb_s"] == 120 and list(df["clusters"]) == [2, 2]
