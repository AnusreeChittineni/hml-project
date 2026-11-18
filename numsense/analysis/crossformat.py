"""Do two units (e.g. sets of blocks vs. digits) share one number line?

For units A and B (same model and layer):
  rsa_rho          second-order: Spearman between A's and B's number-by-number RDMs
  diag_advantage   cross-similarity of the same number minus that of different numbers
                   (means centred within each unit, so a format offset doesn't swamp it)
  cross_dist_rho   distance effect across formats (Spearman of cross-sim vs |a-b|; < 0 = shared)
  decode_rho       ridge readout of log(n) trained on A, tested on B, and the reverse (mean)
  mnl_align        Pearson between the two units' 1-D MDS number lines
Each statistic has a permutation p-value (*_p). Number labels are shuffled: for rsa,
diagonal advantage and distance, B's number means are permuted; for decoding, the training
labels are shuffled. A one-dimensional unit can make any readout or any cross-similarity
correlate with n, so the p-values, not the raw values, are the evidence.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.preprocessing import StandardScaler

from .core import classical_mds_1d, cosine, means_by_number


def _rho(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def _colwise_spearman(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman between each column of P (N, K) and y (N,)."""
    R = np.apply_along_axis(rankdata, 0, P)
    ry = rankdata(y)
    R = R - R.mean(0)
    ry = ry - ry.mean()
    return (R * ry[:, None]).sum(0) / (np.linalg.norm(R, axis=0) * np.linalg.norm(ry) + 1e-12)


def ridge_transfer(Xa, na, Xb, nb, n_perm=200, seed=0, alphas=np.logspace(-1, 5, 13)):
    """Ridge on log(n) trained on A, Spearman on B; plus a shuffled-label null.

    One SVD of A serves the true labels and all permuted label vectors (ridge is linear in y).
    The alpha is chosen by GCV on the true labels and reused for the null.
    """
    Za = StandardScaler().fit_transform(Xa)
    Zb = StandardScaler().fit_transform(Xb)  # per-unit normalisation: tests a shared axis, not a shared offset
    y = np.log(na).astype(float)
    U, s, Vt = np.linalg.svd(Za, full_matrices=False)
    uy = U.T @ (y - y.mean())
    N = len(y)
    best, best_a = np.inf, alphas[0]
    for a in alphas:
        d = s ** 2 / (s ** 2 + a)
        resid = (y - y.mean()) - U @ (d * uy)
        gcv = (resid ** 2).sum() / max(N - d.sum(), 1e-6) ** 2
        if gcv < best:
            best, best_a = gcv, a
    rng = np.random.default_rng(seed)
    Y = np.column_stack([y] + [rng.permutation(y) for _ in range(n_perm)])
    Y = Y - Y.mean(0)
    W = Vt.T @ ((s / (s ** 2 + best_a))[:, None] * (U.T @ Y))
    rhos = _colwise_spearman(Zb @ W, nb)
    rho, null = rhos[0], np.abs(rhos[1:])
    return float(rho), float(null.mean()), float((1 + (null >= rho).sum()) / (1 + n_perm))


def _perms(k, n_perm, seed):
    """(n_perm + 1, k) index array; row 0 is the identity."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.arange(k)] + [rng.permutation(k) for _ in range(n_perm)])


def _pearson_rows(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson between vector x (m,) and each row of Y (P, m)."""
    x = x - x.mean()
    Y = Y - Y.mean(1, keepdims=True)
    return (Y @ x) / (np.linalg.norm(Y, axis=1) * np.linalg.norm(x) + 1e-12)


def _pval(obs, null, greater=True):
    return float((1 + ((null >= obs) if greater else (null <= obs)).sum()) / (1 + len(null)))


def cross_unit(Xa, na, Xb, nb, min_per=4, min_numbers=4, n_perm=500, seed=0) -> dict:
    nsA, MA = means_by_number(Xa, na, min_per)
    nsB, MB = means_by_number(Xb, nb, min_per)
    common = np.intersect1d(nsA, nsB)
    if len(common) < min_numbers:
        return {}
    MA = MA[np.isin(nsA, common)]
    MB = MB[np.isin(nsB, common)]
    Ac, Bc = MA - MA.mean(0), MB - MB.mean(0)
    k = len(common)
    dist = np.abs(common[:, None] - common[None, :]).astype(float)
    iu = np.triu_indices(k, 1)
    C = cosine(Ac, Bc)
    rdmA, rdmB = 1 - cosine(Ac), 1 - cosine(Bc)

    out = dict(n_common=k)
    # Permutation tests, vectorised. Ranking commutes with permuting entries, so rank once
    # and permute the ranks (Spearman = Pearson on ranks).
    P = _perms(k, n_perm, seed)                                     # (n_perm+1, k)
    Cp = C[:, P].transpose(1, 0, 2)                                 # (n_perm+1, k, k): columns permuted
    diag = np.einsum("pii->p", Cp) / k
    offm = (Cp.sum((1, 2)) - diag * k) / (k * k - k)
    adv = diag - offm
    out.update(diag_advantage=float(adv[0]), diag_advantage_p=_pval(adv[0], adv[1:]))
    rC = rankdata(C.ravel()).reshape(k, k)
    cd = _pearson_rows(rankdata(dist.ravel()), rC[:, P].transpose(1, 0, 2).reshape(len(P), -1))
    out.update(cross_dist_rho=float(cd[0]), cross_dist_p=_pval(cd[0], cd[1:], greater=False))
    rB = rankdata(rdmB[iu])
    rB_full = np.zeros((k, k))
    rB_full[iu] = rB
    rB_full = rB_full + rB_full.T
    perm_rdm = np.stack([rB_full[np.ix_(p, p)][iu] for p in P])     # entries permuted, ranks preserved
    rs = _pearson_rows(rankdata(rdmA[iu]), perm_rdm)
    out.update(rsa_rho=float(rs[0]), rsa_p=_pval(rs[0], rs[1:]))

    xa, xb = classical_mds_1d(cosine(MA)), classical_mds_1d(cosine(MB))
    if np.std(xa) > 0 and np.std(xb) > 0:
        # orient each line by its own correlation with n, then compare shapes
        xa = xa if _rho(xa, common) >= 0 else -xa
        xb = xb if _rho(xb, common) >= 0 else -xb
        out["mnl_align"] = float(pearsonr(xa, xb).statistic)
    ma, mb = np.isin(na, common), np.isin(nb, common)
    if ma.sum() > 10 and mb.sum() > 10:
        r1, n1, p1 = ridge_transfer(Xa[ma], na[ma], Xb[mb], nb[mb], seed=seed)
        r2, n2, p2 = ridge_transfer(Xb[mb], nb[mb], Xa[ma], na[ma], seed=seed)
        out.update(decode_a2b=r1, decode_a2b_p=p1, decode_b2a=r2, decode_b2a_p=p2,
                   decode_rho=(r1 + r2) / 2, decode_null=(n1 + n2) / 2,
                   decode_rho_adj=(r1 + r2) / 2 - (n1 + n2) / 2, decode_p=max(p1, p2))
    return out


def crossmodal(img_X, img_n, text_E, text_n, min_per=4, min_numbers=4, n_perm=500, seed=0) -> dict:
    """CLIP only: image-set means (joint embedding space) vs text embeddings of numbers."""
    ns, M = means_by_number(img_X, img_n, min_per)
    common = np.intersect1d(ns, text_n)
    if len(common) < min_numbers:
        return {}
    M = M[np.isin(ns, common)]
    T = text_E[np.isin(text_n, common)]
    C = cosine(M - M.mean(0), T - T.mean(0))
    k = len(common)
    dist = np.abs(common[:, None] - common[None, :]).astype(float)
    Cp = C[:, _perms(k, n_perm, seed)].transpose(1, 0, 2)
    diag = np.einsum("pii->p", Cp) / k
    adv = diag - (Cp.sum((1, 2)) - diag * k) / (k * k - k)
    pred = common[C.argmax(1)]
    return dict(n_common=k, diag_advantage=float(adv[0]), diag_advantage_p=_pval(adv[0], adv[1:]),
                cross_dist_rho=_rho(dist.ravel(), C.ravel()), match_acc=float((pred == common).mean()))
