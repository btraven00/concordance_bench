"""Concordance between runs and seeds: PCA |cos| and subspace, kNN overlap, ARI, Jaccard, 1 - NVI.

Every metric here is defined in docs/metrics.md. Once proven, this becomes the
modules/concordance.py stage.

The metric functions take outputs already aligned to one cell order.
"""

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import normalized_mutual_info_score


# ---- readers (the omni-scrna stage formats) ------------------------------------

def read_embedding(path):
    """embedding_tsv: header cell_id + one column per component; cells as rows."""
    return pd.read_csv(path, sep="\t", index_col=0)


def read_loadings(path):
    """loadings_tsv: header gene_id + one column per component; genes as rows."""
    return pd.read_csv(path, sep="\t", index_col=0)


def read_neighbors(path):
    """neighbors_h5: kNN distances as CSR at the file root, cell_ids alongside."""
    with h5py.File(path, "r") as h5:
        cells = pd.Index(h5["cell_ids"][:].astype(str))
        n = len(cells)
        d = sp.csr_matrix((h5["data"][:], h5["indices"][:], h5["indptr"][:]), shape=(n, n))
    return d, cells


def read_connectivities(path):
    """neighbors_h5: the connectivities (nested group) every Leiden module clusters on, cell_ids alongside."""
    with h5py.File(path, "r") as h5:
        cells = pd.Index(h5["cell_ids"][:].astype(str))
        g, n = h5["connectivities"], len(cells)
        c = sp.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=(n, n))
    return c, cells


def read_clusters(path):
    """clusters_tsv: cell_id, cluster."""
    return pd.read_csv(path, sep="\t", index_col=0).iloc[:, 0].astype(str)


def read_truth(path):
    """rawdata_clusters_truth: cell_id plus label columns (truths, truths_cl)."""
    return pd.read_csv(path, sep="\t", index_col=0).astype(str)


def align_graph(d, cells, order):
    """Reorder a square cell x cell matrix to `order` (a pandas Index of cell ids)."""
    if cells.equals(order):
        return d
    perm = cells.get_indexer(order)
    if (perm < 0).any():
        raise ValueError("kNN graph is missing cells present in the reference order")
    return d[perm][:, perm].tocsr()


# ---- PCA -----------------------------------------------------------------------

def pca_one_minus_abs_cos(a, b):
    """Per component: 1 - |cos| between the two score vectors (sign-invariant)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    k = min(a.shape[1], b.shape[1])
    a, b = a[:, :k], b[:, :k]
    cos = np.abs((a * b).sum(0)) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))
    return 1 - np.clip(cos, 0, 1)


def pca_basis(a, k):
    """Orthonormal basis of the span of the first k components (cells x k)."""
    q, _ = np.linalg.qr(np.asarray(a, dtype=np.float64)[:, :k])
    return q


def pca_max_angle(a, b, k=None, qa=None, qb=None):
    """Largest principal angle (degrees) between the spans of the first k components.

    Pass precomputed bases (pca_basis) as qa, qb to reuse them across pairs. Uses the
    sine form, which stays accurate for the tiny angles between near-identical runs
    (the cosine form, arccos of ~1, does not).
    """
    qa = pca_basis(a, k) if qa is None else qa
    qb = pca_basis(b, k) if qb is None else qb
    resid = qb - qa @ (qa.T @ qb)  # part of b's span outside a's span
    s = np.sqrt(max(np.linalg.eigvalsh(resid.T @ resid)[-1], 0.0))  # its largest singular value
    return float(np.degrees(np.arcsin(min(s, 1.0))))


# ---- kNN -----------------------------------------------------------------------

def pca_fidelity(v_exact, variance, v_other):
    """Share of the exact top-k variance that another solver's subspace holds.

    sum_i lambda_i * ||Q^T v_i||^2 / sum_i lambda_i, with v_i the exact component i
    (genes x k columns), lambda_i its variance, and Q an orthonormal basis of the other
    solver's loadings (orthonormalised: not every solver returns exactly orthonormal
    loadings). In [0, 1]. A missed component costs its share of the variance; rotations
    inside the subspace (near-equal eigenvalues) and sign flips cost nothing.
    """
    v = np.asarray(v_exact, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=0, keepdims=True)
    q, _ = np.linalg.qr(np.asarray(v_other, dtype=np.float64))
    captured = ((q.T @ v) ** 2).sum(axis=0)
    w = np.asarray(variance, dtype=np.float64)
    return float((w * captured).sum() / w.sum())


def pca_agreement(v_a, var_a, v_b, var_b):
    """pca_fidelity between two runs of one solver (seeds), averaged over both directions."""
    return 0.5 * (pca_fidelity(v_a, var_a, v_b) + pca_fidelity(v_b, var_b, v_a))


def neighbours_per_cell(d):
    """Stored neighbours per cell, not counting the cell itself (median over cells)."""
    c = d.tocoo()
    return int(np.median(np.bincount(c.row[c.row != c.col], minlength=d.shape[0])))


def _nearest_keys(d, k):
    """Each cell's k nearest stored neighbours (by distance, self excluded), as row * n + col.

    Modules do not store the same number of neighbours: scanpy keeps n_neighbors - 1
    on its exact path but pynndescent's raw n_neighbors (+ self) on its approximate
    path. Comparing the k nearest on both sides compares like with like. Stored zero
    distances to other cells (duplicates) are kept: they are real neighbours.
    """
    c = d.tocoo()
    keep = c.row != c.col
    rows, cols, dist = c.row[keep].astype(np.int64), c.col[keep], c.data[keep]
    order = np.lexsort((cols, dist, rows))  # by row, then distance, then index for ties
    rows, cols = rows[order], cols[order]
    start = np.searchsorted(rows, rows)  # first position of each row
    take = (np.arange(len(rows)) - start) < k
    return rows[take] * d.shape[0] + cols[take], rows[take]


def nearest(d, k):
    """Each cell's k nearest neighbours as sorted keys plus their rows, for reuse across pairs."""
    keys, rows = _nearest_keys(d, k)
    order = np.argsort(keys)
    return keys[order], rows[order], d.shape[0]


def knn_shared_fraction(d1, d2, k=None, n1=None, n2=None):
    """Per cell: share of its k nearest neighbours that the two graphs have in common.

    k defaults to the smaller of the two graphs' neighbours per cell. Pass
    precomputed nearest(d, k) as n1, n2 to reuse them across pairs.
    """
    if k is None:
        k = min(neighbours_per_cell(d1), neighbours_per_cell(d2))
    k1, r1, n = nearest(d1, k) if n1 is None else n1
    k2, r2, _ = nearest(d2, k) if n2 is None else n2
    pos = np.searchsorted(k2, k1).clip(max=len(k2) - 1)
    shared = np.bincount(r1[k2[pos] == k1], minlength=n)
    size = np.maximum(np.bincount(r1, minlength=n), np.bincount(r2, minlength=n))
    return np.divide(shared, size, out=np.ones(n), where=size > 0)


# ---- clustering ----------------------------------------------------------------

def codes(labels):
    """Labels as integer codes 0..m-1: compute once per clustering, reuse for every pair."""
    return pd.factorize(np.asarray(labels))[0]


def _comb2(x):
    x = x.astype(np.float64)
    return (x * (x - 1) / 2).sum()


def ari(a, b):
    """Adjusted Rand index (same value as sklearn's), fast on integer codes from codes()."""
    a = a if np.issubdtype(np.asarray(a).dtype, np.integer) else codes(a)
    b = b if np.issubdtype(np.asarray(b).dtype, np.integer) else codes(b)
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    nb = int(b.max()) + 1
    table = np.bincount(a * nb + b, minlength=(int(a.max()) + 1) * nb)
    sum_ij = _comb2(table)
    sum_a, sum_b = _comb2(np.bincount(a)), _comb2(np.bincount(b))
    total = len(a) * (len(a) - 1) / 2
    expected = sum_a * sum_b / total
    top = (sum_a + sum_b) / 2
    if top == expected:  # both partitions trivial (one cluster each, or all singletons)
        return 1.0
    return float((sum_ij - expected) / (top - expected))


def bari(truth, clusters):
    """Balanced ARI of Maan et al. 2024, written from the balanced-clustering package's
    balanced_adjusted_rand_index, step for step: the ARI on a contingency table whose rows, the
    true labels, are each rescaled to the mean label size and truncated to whole cells. Every
    label then weighs the same, however many cells it has, so splitting a large type costs no
    more than splitting a rare one. Not symmetric: the labels come first. Integer codes."""
    a, b = np.asarray(truth, dtype=np.int64), np.asarray(clusters, dtype=np.int64)
    nb = int(b.max()) + 1
    table = np.bincount(a * nb + b, minlength=(int(a.max()) + 1) * nb).reshape(-1, nb).astype(np.float64)
    sizes = table.sum(axis=1)
    table = (table * (1 / (sizes / round(sizes.mean())))[:, None]).astype(np.int64)
    n, ss = len(a), int((table ** 2).sum())  # n stays the real cell count, as in the package
    tp = ss - n
    fp = int((table @ table.sum(axis=0)).sum()) - ss
    fn = int((table.T @ table.sum(axis=1)).sum()) - ss
    tn = n * n - fp - fn - ss
    if fn == 0 and fp == 0:
        return 1.0
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def _contingency(a, b):
    """Sparse contingency table of two integer-coded partitions, and their cluster sizes."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    n = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(a.max() + 1, b.max() + 1)).tocsr()
    n.sum_duplicates()
    return n, np.bincount(a), np.bincount(b)


def jaccard_best_match(a, b):
    """(per cluster of a, per cluster of b): each cluster's Jaccard index |A ∩ B| / |A ∪ B| with
    its best-matching cluster in the other partition (as in clusterboot). Integer codes."""
    n, sa, sb = _contingency(a, b)
    c = n.tocoo()
    j = c.data / (sa[c.row] + sb[c.col] - c.data)
    best_a = np.zeros(len(sa))
    np.maximum.at(best_a, c.row, j)
    best_b = np.zeros(len(sb))
    np.maximum.at(best_b, c.col, j)
    return best_a, best_b


def celltype_scores(a, b):
    """Per cluster of a (a reference label): (best-match Jaccard, one-vs-rest ARI, one-vs-rest
    1 - NVI), all against the cluster of b that matches it best by Jaccard. The ARI and 1 - NVI
    are those of the two-way splits {in the label, not} and {in that cluster, not}: 1 when the
    cluster is exactly the cell type, about 0 when it is no better than chance, defined for every
    label however small. Integer codes."""
    n, sa, sb = _contingency(a, b)
    c = n.tocoo()
    j = c.data / (sa[c.row] + sb[c.col] - c.data)
    best_j = np.zeros(len(sa))
    best_col = np.zeros(len(sa), dtype=np.int64)
    order = np.lexsort((-c.col, j))           # per label the last entry is its best (ties: lowest cluster)
    best_j[c.row[order]] = j[order]
    best_col[c.row[order]] = c.col[order]
    n11 = np.asarray(n[np.arange(len(sa)), best_col]).ravel()
    N = float(len(np.asarray(a)))
    ai, bj = sa.astype(float), sb[best_col].astype(float)
    cells = np.stack([n11, ai - n11, bj - n11, N - ai - bj + n11])

    def c2(x):
        return x * (x - 1) / 2

    index = c2(cells).sum(axis=0)
    rows, cols = c2(ai) + c2(N - ai), c2(bj) + c2(N - bj)
    expected = rows * cols / c2(N)
    top = (rows + cols) / 2 - expected
    with np.errstate(invalid="ignore", divide="ignore"):
        best_ari = np.where(top > 0, (index - expected) / top, np.nan)
    # 1 - NVI of the same 2 x 2 table: I / H(joint), from its four cells and their margins
    p = cells / N
    pa, pb = np.stack([ai, N - ai]) / N, np.stack([bj, N - bj]) / N
    h_joint = -_xlogx(p).sum(axis=0)
    mi = -_xlogx(pa).sum(axis=0) - _xlogx(pb).sum(axis=0) - h_joint  # I = H(a) + H(b) - H(a, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        best_nvi = np.where(h_joint > 0, np.clip(mi / h_joint, 0, 1), 1.0)
    return best_j, best_ari, best_nvi


def _xlogx(p):
    """p log p, 0 where p is 0 (natural log)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p)
    nz = p > 0
    out[nz] = p[nz] * np.log(p[nz])
    return out


def nvi(a, b):
    """1 - NVI, the normalised variation of information as an agreement: I(a; b) / H(a, b), with
    VI = H(a | b) + H(b | a) = H(a, b) - I(a; b) and NVI = VI / H(a, b). In [0, 1]; 1 for identical
    partitions, 0 for independent ones. A true distance before the 1 - (unlike NMI's
    normalisations); every cell counts the same, so it is not dominated by pairs in the largest
    clusters as ARI is. Integer codes."""
    n, sa, sb = _contingency(a, b)
    total = float(sa.sum())
    h_joint = -_xlogx(n.data / total).sum()
    if h_joint == 0:  # one cluster each: identical
        return 1.0
    mi = -_xlogx(sa / total).sum() - _xlogx(sb / total).sum() - h_joint  # I = H(a) + H(b) - H(a, b)
    return float(np.clip(mi / h_joint, 0.0, 1.0))


def jaccard(a, b):
    """Symmetric best-match Jaccard: the mean over clusters (unweighted: every cluster counts
    the same, however small) in each direction, averaged over the two directions."""
    ja, jb = jaccard_best_match(a, b)
    return float((ja.mean() + jb.mean()) / 2)


def modularity(graph, labels, resolution=1.0):
    """Weighted Newman modularity of a partition of an undirected graph, at a resolution
    (the Reichardt-Bornholdt / RB-configuration objective leidenalg, igraph and cuGraph use).

    The objective every Leiden module here maximises on the same connectivities, so
    comparing it across implementations says whether one finds worse partitions or
    only different, equally good ones. graph: symmetric CSR; labels: integer codes.
    Q = sum over clusters of (weight inside / 2m) - resolution * (degree of cluster / 2m)^2.
    """
    c = graph.tocoo()
    two_m = c.data.sum()
    labels = np.asarray(labels)
    k = labels.max() + 1
    same = labels[c.row] == labels[c.col]
    inside = np.bincount(labels[c.row[same]], weights=c.data[same], minlength=k)
    degree = np.bincount(labels, weights=np.asarray(graph.sum(axis=1)).ravel(), minlength=k)
    return float(inside.sum() / two_m - resolution * np.sum((degree / two_m) ** 2))


def nmi(a, b):
    return float(normalized_mutual_info_score(a, b))
