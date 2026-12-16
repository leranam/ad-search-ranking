import gc
import time

import numpy as np
import polars as pl
import psutil
from scipy import sparse

t = time.time()


def log(*args):
    print(
        round(time.time() - t, 1),
        *args,
        "avail",
        int(psutil.virtual_memory().available / 1e6),
        flush=True,
    )


c = pl.col


def data(col):
    return pl.concat(
        [pl.scan_parquet(s + ".parquet").select(c(col)) for s in ("train", "test")]
    ).collect()


a = data("search_id").select(c("search_id").rle_id().alias("g"))["g"].to_numpy().astype("int32")
n = len(a)
starts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1].astype("int32")
sizes = np.diff(np.r_[starts, n]).astype("int32")
G = len(starts)
wanted = np.r_[np.load("use_train.npy"), np.load("use_test.npy")]
log("groups", n, G)


def tokens(name, once):
    df = data(name)
    if once:
        df = df[starts]
    token = c("w").str.slice(0, 5)
    df = (
        df.select(
            c(name)
            .str.to_lowercase()
            .str.replace_all("ё", "е")
            .str.extract_all(r"[a-zа-я]+|[0-9]+")
            .alias("w")
        )
        .with_row_index("i")
        .explode("w", empty_as_null=True)
        .with_columns(token.fill_null("EMPTY").alias("w"))
    )
    log(name, "explode", df.shape)
    df = df.select(c("i"), c("w").cast(pl.Enum(df["w"].unique().sort())).to_physical().cast(pl.Int32))
    w = df["w"].to_numpy().copy()
    idx = df["i"].to_numpy()
    ptr = np.r_[0, np.bincount(idx, minlength=int(idx[-1]) + 1).cumsum()].astype("int32")
    m = sparse.csr_matrix(
        (np.ones(len(w), np.float32), w, ptr), shape=(len(ptr) - 1, int(w.max()) + 1)
    )
    m.sum_duplicates()
    m.data.fill(1)
    log(name, "tokens", m.shape, m.nnz)
    return m


q = tokens("query", True)
u = tokens("title", False)
gc.collect()
log("before")
B = sparse.csr_matrix(
    (np.ones(n, np.float32), np.arange(n, dtype="int32"), np.r_[starts, np.int32(n)]), shape=(G, n)
)
gu = B @ u
gu.sort_indices()
del B
qt = q.T.tocsr() @ gu
qt.sort_indices()
fq = np.asarray(q.T @ sizes, dtype="float32").ravel()
ft = np.asarray(u.sum(axis=0)).ravel()
log("counts", qt.shape, qt.nnz, gu.nnz)
names = "sem_pmi sem_pmi_max sem_pmi_min sem_dice sem_dice_min sem_dice_max sem_recall sem_recall_min sem_exact sem_prec sem_mass sem_dist sem_td sem_fmin sem_favg sem_rare".split()
out = np.empty((wanted.sum(), len(names)), np.float32)
k = 0
for start in range(0, G, 2000):
    end = min(G, start + 2000)
    idx = np.arange(starts[start], starts[end] if end < G else n)
    idx = idx[wanted[idx]]
    if not len(idx):
        continue
    stamp = a[idx]
    Q = q[stamp]
    T = u[idx]
    qlen = np.diff(Q.indptr)
    tlen = np.diff(T.indptr)
    groups = np.repeat(stamp, tlen)
    tix = T.indices
    nx = np.asarray(gu[groups, tix]).ravel()
    tcnt = ft[tix] - nx
    offset = np.repeat(T.indptr[:-1], qlen)
    cnt = np.repeat(tlen, qlen)
    low = cnt.cumsum() - cnt
    ind = np.arange(cnt.sum(), dtype="int32") + np.repeat(offset - low, cnt)
    Qid = np.repeat(Q.indices, cnt)
    Tid = tix[ind]
    cross = np.maximum(np.asarray(qt[Qid, Tid]).ravel() - nx[ind], 0)
    qcnt = np.repeat(fq[Q.indices] - np.repeat(sizes[stamp], qlen), cnt)
    expect = tcnt[ind] * qcnt / n
    pmi = np.maximum(np.log((cross + 4) / (expect + 4)), 0)
    dice = (2 * cross) / (tcnt[ind] + qcnt + 35)
    recall = cross / (qcnt + 20)
    precision = cross / (tcnt[ind] + 25)
    wmax = lambda ar: np.maximum.reduceat(ar, low)
    qmean = lambda ar: np.add.reduceat(ar, Q.indptr[:-1]) / qlen
    qmax = lambda ar: np.maximum.reduceat(ar, Q.indptr[:-1])
    qmin = lambda ar: np.minimum.reduceat(ar, Q.indptr[:-1])
    tmean = lambda ar: np.add.reduceat(ar, T.indptr[:-1]) / tlen
    tmax = np.zeros(len(tix), np.float32)
    np.maximum.at(tmax, ind, dice)
    z = [
        qmean(wmax(pmi)),
        qmax(wmax(pmi)),
        qmin(wmax(pmi)),
        qmean(wmax(dice)),
        qmin(wmax(dice)),
        qmax(wmax(dice)),
        qmean(wmax(recall)),
        qmin(wmax(recall)),
        qmean((wmax(dice) > 0.15).astype("float32")),
        qmean(wmax(precision)),
        qmean(np.add.reduceat(recall, low)),
        tmean(tmax),
        tmean(tmax**0.4),
        np.minimum.reduceat(tcnt, T.indptr[:-1]),
        tmean(np.log1p(tcnt)),
        tmean((tcnt < 10).astype("float32")),
    ]
    out[k : k + len(idx)] = np.stack(z, axis=1)
    k += len(idx)
    if start % 20000 == 0:
        log("match", start, k)
assert k == len(out)
df = pl.DataFrame(out, schema=names, orient="row").with_columns(pl.Series("g", a[wanted]))
expr = []
for key in "sem_pmi sem_dice sem_recall sem_prec sem_td sem_favg".split():
    x = c(key)
    expr.extend(
        [
            (x - x.mean().over("g")).alias(key + "_delta"),
            x.rank("average", descending=True).over("g").alias(key + "_rank"),
        ]
    )
df = df.with_columns(expr).drop("g")
cut = np.load("use_train.npy").sum()
df[: int(cut)].write_parquet("assoc_train.parquet")
df[int(cut) :].write_parquet("assoc_test.parquet")
log("done", df.shape)
