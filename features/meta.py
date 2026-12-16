import time

import numpy as np
import polars as pl
import psutil

t = time.time()
c = pl.col


def log(*args):
    print(
        round(time.time() - t, 1),
        *args,
        "avail",
        int(psutil.virtual_memory().available / 1e6),
        flush=True,
    )


def loadfile(s):
    f = pl.scan_parquet(s + ".parquet")
    return f.select(
        c("search_id").rle_id().cast(pl.Int32).alias("gid"),
        c("item_id").hash().alias("it"),
        c("query").str.to_lowercase().hash().alias("q"),
        c("title").str.to_lowercase().hash().alias("tt"),
        "day",
        "location_id",
        "pctr",
        "price",
        (c("target") if s == "train" else pl.lit(0, dtype=pl.Int8)).alias("y"),
    ).collect()


a = loadfile("train")
b = loadfile("test")
n = len(a)
log(n, len(b))
df = pl.concat([a, b.with_columns(gid=c("gid") + a["gid"].max() + 1)]).with_columns(
    used=((c("y").max().over("gid") > 0) | (c("day") >= 8))
)
del a, b
log("used", df["used"].sum())
r = df.filter(c("used")).select("gid", "day", "y")
for name, keys in [
    ("item", ["it"]),
    ("itemq", ["it", "q"]),
    ("title", ["tt"]),
    ("title_loc", ["tt", "location_id"]),
    ("titleq", ["tt", "q"]),
    ("query", ["q"]),
    ("localq", ["q", "location_id"]),
]:
    v = pl.len().over(keys)
    r = r.with_columns(df.select(v.alias("f_" + name)).filter(df["used"]).to_series())
    log(name)
    if name in ["item", "itemq", "title", "titleq"]:
        r = r.with_columns(
            df.select(((c("pctr").sum().over(keys) - c("pctr")) / (v - 1)).alias("p_" + name))
            .filter(df["used"])
            .to_series()
        )
        log("agg")
for name, keys in [("item", ["it"]), ("title", ["tt"])]:
    r = r.with_columns(
        df.select((c("q").n_unique().over(keys)).alias("nq_" + name)).filter(df["used"]).to_series()
    )
    log("uniq", name)
for s, j, k in [("train", 0, n), ("test", n, len(df))]:
    dd = df[j:k]
    used = dd["used"].to_numpy()
    np.save("use_" + s, used)
    sel = r.filter((c("day") <= 4) if s == "train" else (c("day") >= 8))
    sel.write_parquet("meta_" + s + ".parquet")
    log("saved", s)
