import gc
import sys

import numpy as np
import polars as pl

c = pl.col


def build(s, dayindex, used):
    ids = np.flatnonzero(dayindex).astype(np.uint32)
    dd = (
        pl.scan_parquet(s + ".parquet")
        .filter(pl.Series(dayindex))
        .select(
            c("search_id").rle_id().alias("g"),
            c("item_id").hash().alias("i"),
            c("item_age_days").alias("a"),
            c("pctr").alias("p"),
            c("query").hash().alias("q"),
            c("user_views_7d").alias("v"),
        )
        .collect()
    )
    dd = dd.with_row_index("idx").with_columns(sz=pl.len().over("g"), out=pl.Series(used[ids]))
    d = dd.filter(pl.len().over("i") > 1)
    diag = dd.filter("out").select("idx", "g")
    del dd
    j = (
        d.filter("out")
        .join(d.drop("out", "idx"), on="i", suffix="2")
        .filter(c("g") != c("g2"))
        .select(
            "idx",
            "g",
            "g2",
            "sz",
            "p",
            (c("p2") - c("p")).alias("delta"),
            ((c("p2") + 0.001) / (c("p") + 0.001)).log().alias("logd"),
            ((c("a2") - c("a")) * 86400).alias("dt"),
            (c("q") == c("q2")).alias("same"),
            (c("v") == c("v2")).fill_null(False).alias("sv"),
        )
    )
    del d
    ks = ["g", "g2"]
    med = j.group_by(ks).agg(
        pl.len().alias("n"),
        c("dt").median(),
        c("delta").median().alias("center"),
        c("logd").median().alias("mid"),
        (c("delta").abs() > 0.006).sum().alias("nchange"),
        c("delta").abs().median().alias("dev"),
        c("logd").abs().median().alias("ldev"),
        c("delta").max().alias("maxd"),
    )
    j = (
        j.drop("dt")
        .join(med, on=ks)
        .with_columns(
            norm=(c("delta") - c("center")) / (c("dev") + 0.001),
            lnorm=(c("logd") - c("mid")) / (c("ldev") + 0.01),
            rest=c("delta") - c("center"),
            act=(c("n") >= 3) & (c("dt") < 7200) & (c("sv") | (c("n") >= 10)),
            rel=c("n") / c("sz"),
        )
    )
    near = j.filter((c("dt") > 0) & c("act")).sort("dt")
    adj = j.filter(c("dt") > 0).sort("dt")
    pre = j.filter((c("dt") < 0) & c("act")).sort("dt", descending=True)
    future = near.group_by("idx").agg(
        c("dt").first().alias("time"),
        c("n").first().alias("overlap"),
        c("rel").first().alias("rel"),
        c("nchange").first().alias("changed"),
        c("dev").first().alias("dev"),
        c("maxd").first().alias("mx"),
        c("delta").first().alias("jump"),
        c("rest").first().alias("centered"),
        c("logd").first().alias("log"),
        c("norm").first().alias("norm"),
        c("lnorm").first().alias("lnorm"),
        c("norm").max().alias("peak"),
        c("lnorm").max().alias("lpeak"),
        c("rest").max().alias("best"),
    )
    allpost = adj.group_by("idx").agg(
        c("delta").first().alias("dall"),
        c("dt").first().alias("tall"),
        c("n").first().alias("nall"),
        c("delta").max().alias("pall"),
    )
    past = pre.group_by("idx").agg(
        c("norm").first().alias("prev"), c("dt").first().alias("prev_dt")
    )
    z = (
        diag.join(future, on="idx", how="left", maintain_order="left")
        .join(past, on="idx", how="left", maintain_order="left")
        .join(
            allpost,
            on="idx",
            how="left",
            maintain_order="left",
        )
    )
    assert (z["idx"].to_numpy() == np.flatnonzero(used[ids])).all()
    return z.drop("idx", "g").select(pl.all().cast(pl.Float32).name.prefix("pn_"))


def run(s):
    days = pl.read_parquet(s + ".parquet", columns=["day"])["day"].to_numpy()
    used = np.load("use_" + s + ".npy")
    output = None
    for day in sorted(np.unique(days), reverse=True):
        x = build(s, days == day, used)
        if output is None:
            output = np.empty((used.sum(), len(x.columns)), dtype="float32")
        output[days[used] == day] = x.to_numpy()
        gc.collect()
    r = pl.DataFrame(output, schema=x.columns, orient="row").fill_nan(None)
    r.write_parquet("pcnew_" + s + ".parquet")
    m = pl.read_parquet("feat_" + s + ".parquet", columns=["day"])
    assert (m["day"].to_numpy() == days[used]).all()


if __name__ == "__main__":
    for s in sys.argv[1:] or ("train", "test"):
        run(s)
