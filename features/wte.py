import os

os.environ["POLARS_MAX_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import gc

import numpy as np
import polars as pl
import pyarrow.parquet as pq

c = pl.col


def blocks(s):
    use = np.load("use_" + s + ".npy")
    offset = 0
    j = 0

    def tok(name):
        return (
            c(name)
            .str.to_lowercase()
            .str.replace_all("ё", "е")
            .str.extract_all("[a-zа-я]+|[0-9]+")
            .list.eval(pl.element().str.slice(0, 5).hash())
            .list.unique()
        )

    for batch in pq.ParquetFile(s + ".parquet").iter_batches(
        batch_size=65536,
        columns=["title", "query"],
        use_threads=False,
    ):
        x = pl.from_arrow(batch).filter(pl.Series(use[offset : offset + len(batch)]))
        offset += len(batch)
        if not len(x):
            continue
        x = x.select(tok("title").alias("t"), tok("query").alias("q"))
        y = x.select(
            c("t").list.set_difference(c("q")).alias("extra"),
            c("t").list.set_intersection(c("q")).alias("common"),
        ).select(pl.concat_list("extra", "common").alias("w"), c("extra").list.len().alias("n"))
        z = y.with_row_index("i").explode("w", empty_as_null=True)
        row = z["i"].to_numpy().astype("int32")
        terms = z["w"].fill_null(0).to_numpy()
        starts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1].astype("int32")
        extra = np.arange(len(row), dtype="int32") < starts[row] + z["n"].to_numpy()
        yield (row + j, terms, extra)
        j += len(x)
    assert j == use.sum()


def training():
    df = pl.read_parquet(
        "feat_train.parquet",
        columns="gid day y pc_z blend_text_delta vu_abs_pct seen age_pct match_idf_delta".split(),
    )
    df = df.with_columns(
        (c("y") / (c("y").rank("ordinal", descending=True).over("gid") + 1).log(2)).alias("d"),
        (
            0.32 * c("pc_z").fill_null(0).clip(-3, 3)
            + 0.85 * c("blend_text_delta")
            + 0.42 * c("match_idf_delta")
            - 0.54 * c("vu_abs_pct").fill_null(0.5)
            + 1.4 * (c("seen") > 0).fill_null(False)
            - 0.2 * c("age_pct")
        )
        .exp()
        .alias("p"),
    )
    df = df.with_columns(
        pl.when(c("y").rank("ordinal", descending=True).over("gid") <= 10)
        .then(c("d"))
        .otherwise(0)
        .alias("d")
    )
    df = df.with_columns((c("y") / c("d").sum().over("gid")).alias("actual"))
    df = df.with_columns(
        (c("actual").sum().over("gid") * c("p") / c("p").sum().over("gid")).alias("expect"),
        c("actual").mean().over("gid").alias("raw"),
    )
    data = df.select("actual", "expect", "raw").to_numpy()
    assert np.isfinite(data).all()
    return (data, df["day"].to_numpy(), df["gid"])


def collect():
    chunks = list(blocks("train"))
    row, terms, ext = [np.concatenate(v) for v in zip(*chunks)]
    del chunks
    vocab = np.unique(terms)
    idx = np.searchsorted(vocab, terms).astype("int32")
    del terms
    return (row, idx, ext, vocab)


data, day, gid = training()
row, idx, ext, vocab = collect()
V = len(vocab)
mass = np.zeros((5, V + 1, 3))

for d in range(5):
    mask = day[row] == d
    di = idx[mask]
    ri = row[mask]
    for col in range(3):
        mass[d, :, col] = np.bincount(di, weights=data[ri, col], minlength=V + 1)
del di, ri, mask, data


def table(m):
    a, e, b = m.T
    return np.stack(
        [np.log((a + 4) / (e + 4)), np.log((a + 6) / (b + 6)), np.log((a + 20) / (e + 20))],
        axis=1,
    ).astype("float32")


def predict(ind, rows, extra, start, tab):
    w = tab[ind]
    x, r, h = w.T
    sm = lambda z: np.add.reduceat(z, start)
    mn = lambda z: np.minimum.reduceat(z, start)
    mx = lambda z: np.maximum.reduceat(z, start)
    leng = np.diff(np.r_[start, len(ind)])
    e = x * extra
    return np.stack(
        [
            sm(x),
            sm(x) / leng,
            mn(x),
            mx(x),
            sm(e),
            mn(e),
            mx(e),
            sm(r),
            mn(r),
            mx(r),
            sm(h),
            sm(h * extra),
        ],
        axis=1,
    ).astype("float32")


def save(out, ids, split, s):
    names = [
        "wt_" + f for f in "sum avg min max exsum exmin exmax rsum rmin rmax shrunk shex".split()
    ]
    frame = pl.DataFrame(out, schema=names, orient="row").with_columns(ids)
    frame = frame.with_columns(
        (c("wt_sum") - c("wt_sum").mean().over("gid")).alias("wt_delta"),
        (c("wt_rsum") - c("wt_rsum").mean().over("gid")).alias("wt_rdelta"),
        c("wt_shrunk").rank("average", descending=True).over("gid").alias("wt_rank"),
    ).drop("gid")
    assert frame.height == len(ids) and np.isfinite(out).all()
    frame.write_parquet("wte" + str(split) + "_" + s + ".parquet")


for split in [4, 5]:
    result = np.empty((len(day), 12), dtype="float32")
    for d in range(5):
        ref = [j for j in range(split) if j != d]
        tab = table(mass[ref].sum(axis=0))
        mask = day[row] == d
        rows = row[mask]
        start = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1].astype("int32")
        assert len(start) == (day == d).sum()
        result[day == d] = predict(idx[mask], rows, ext[mask], start, tab)
    save(result, gid, split, "train")

del row, idx, ext, rows, tab, mask, result
gc.collect()

tab = table(mass.sum(axis=0))
testids = pl.read_parquet("feat_test.parquet", columns=["gid"])["gid"]
out = np.empty((len(testids), 12), dtype="float32")
for rows, terms, extra in blocks("test"):
    x = np.searchsorted(vocab, terms)
    x[vocab[np.minimum(x, V - 1)] != terms] = V
    start = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1].astype("int32")
    out[rows[start]] = predict(x, rows, extra, start, tab)
save(out, testids, 5, "test")
