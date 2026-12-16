import sys

import numpy as np
import polars as pl

c = pl.col


def extract(df):
    p = c("pc")
    h = c("h")
    x = c("x")
    df = df.with_columns(h=h.mode().sort().first().over("g"), sz=pl.len().over("g"))
    i = df["i"].to_numpy()
    k = df["k"].to_numpy()
    age = df["a"].to_numpy().astype("float64")
    pc = df["pc"].to_numpy()
    sort = np.lexsort((age, i, k))
    idx = np.empty_like(sort)
    idx[sort] = np.arange(len(sort))
    valid = (i[sort[1:]] == i[sort[:-1]]) & (k[sort[1:]] == k[sort[:-1]])
    nextrow = sort[np.minimum(idx + 1, len(sort) - 1)]
    prevrow = sort[np.maximum(idx - 1, 0)]
    vnext = np.r_[valid, False][idx]
    vprev = np.r_[False, valid][idx]
    fd = np.where(vnext, pc[nextrow] - pc, np.nan)
    bd = np.where(vprev, pc - pc[prevrow], np.nan)
    sec = np.where(vnext, (age[nextrow] - age) * 86400, np.nan).astype("float32")
    delay = np.where(vprev, (age - age[prevrow]) * 86400, np.nan).astype("float32")
    df = df.with_columns(
        pl.Series("forward", fd).fill_nan(None),
        pl.Series("past", bd).fill_nan(None),
        pl.Series("sec", sec).fill_nan(None),
        pl.Series("elapsed", delay).fill_nan(None),
        pl.Series("g2", df["g"].to_numpy()[nextrow]).set(pl.Series(~vnext), None),
    )
    del age, sort, idx, nextrow, prevrow, i, k
    pair = ["g", "g2"]
    delta = c("forward")
    df = df.with_columns(
        support=delta.count().over("g"),
        gap=delta - delta.median().over(pair),
        st=delta.std().over(pair),
        pairs=delta.count().over(pair),
        avgprice=x.median().over("k"),
        gp=x.median().over("g"),
        fav=pl.when((c("s") > 0) | (delta > 0.013)).then(x).otherwise(None).median().over("k"),
        hist=pl.when(c("s") > 0).then(x).otherwise(None).median().over("k"),
        pgap=delta / (p + 0.01),
        latest=h.max().over("k") - h,
        early=h - h.min().over("k"),
        exact=c("x") == c("m"),
        npage=c("g").n_unique().over("k"),
    )
    df = df.with_columns(
        favdist=(x - c("fav")).abs(),
        histdist=(x - c("hist")).abs(),
        median_diff=(x - c("avgprice")).abs(),
        relative=c("gap") / (c("st") + 0.0005),
        maxdiff=delta - delta.max().over("g"),
        toward=delta.rank("min", descending=True).over("g"),
        seen_gap=(c("s_h") - h).abs(),
        seen_rank=c("s_h").rank("min").over("g"),
        share=c("support") / c("sz"),
        budget_delta=(x - c("m")).abs() - (x - c("avgprice")).abs(),
    )
    names = "forward past sec elapsed gap pairs pgap relative maxdiff toward share favdist histdist median_diff budget_delta exact seen_gap seen_rank npage early latest".split()
    return df.select("row", *[c(f).cast(pl.Float32).alias("pers_" + f) for f in names])


def run(s):
    a = (
        pl.scan_parquet(s + ".parquet")
        .select(
            c("day"),
            c("search_id").rle_id().cast(pl.UInt32).alias("g"),
            c("item_id").hash().alias("i"),
            pl.struct("query", "location_id", "user_views_7d").hash().alias("k"),
            c("item_age_days").alias("a"),
            c("pctr").alias("pc"),
            c("price").log1p().alias("x"),
            c("user_logcat_hours_since_view").alias("h"),
            c("user_item_views_7d").alias("s"),
            c("user_item_hours_since_view").alias("s_h"),
            c("user_logcat_median_view_price_7d").log1p().alias("m"),
        )
        .collect()
        .with_row_index("row")
    )
    use = np.load("use_" + s + ".npy")
    out = []
    for day in sorted(a["day"].unique()):
        x = a.filter(c("day") == day)
        p = extract(x)
        out.append(p.filter(pl.Series(use[p["row"].to_numpy()])))
        del p, x
    del a
    df = pl.concat(out).sort("row")
    assert np.array_equal(df["row"].to_numpy(), np.flatnonzero(use))
    df = df.drop("row")
    df.write_parquet("pers_" + s + ".parquet")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("test", "train"):
        run(name)
