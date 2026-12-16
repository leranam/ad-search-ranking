import numpy as np
import polars as pl

c = pl.col

files = ["train", "test"]
df = pl.concat(
    [
        pl.scan_parquet(s + ".parquet").select(
            c("search_id").hash().alias("g"),
            c("item_id").hash().alias("it"),
            c("query").str.to_lowercase().hash().alias("q"),
            c("title").str.to_lowercase().hash().alias("tt"),
            c("day"),
            "category",
            "pctr",
            c("price").log1p().alias("p"),
            c("item_age_days").log1p().alias("a"),
        )
        for s in files
    ]
).collect()

use = pl.Series(np.r_[np.load("use_train.npy"), np.load("use_test.npy")])
ntrain = int(np.load("use_train.npy").sum())
pc = c("pctr")
p = c("p")
g = "g"
df = df.with_columns(
    reg=c("day") >= 3,
    b=pc > 0.165,
    mm=pc.mean().over(g),
    st=pc.std().over(g),
    z=(pc - pc.mean().over(g)) / (pc.std().over(g) + 0.002),
    d=pc - pc.mean().over(g),
    u=pc / (pc.mean().over(g) + 0.0001),
    r=pc.rank("average", descending=True).over(g) / pl.len().over(g),
)

df = df.with_columns(
    bm=pc.mean().over([g, "b"]),
    bs=pc.std().over([g, "b"]),
    bn=pl.len().over([g, "b"]),
    cm=pc.mean().over(["category", "reg", "b"]),
    cs=pc.std().over(["category", "reg", "b"]),
    n=pl.len().over(g),
)
df = df.with_columns(
    bpc=pc - c("bm"),
    cpz=(pc - c("cm")) / c("cs"),
    bfrac=c("bn") / c("n"),
    bpz=(pc - c("bm")) / (c("bs") + 0.002),
    bratio=pc / (c("bm") + 0.0001),
)
df = df.with_columns(
    zb=c("bpz").fill_null(0) * c("bfrac") + c("cpz") * (1 - c("bfrac")),
    zmix=c("cpz") - c("cpz").mean().over(g),
)

sel = df.filter(use)
r = sel.select("g", "day", "bfrac", "bpz", "bm", "bs", "cpz", "bratio", "zb", "zmix")

for kind, keys, metrics in [
    ("i", ["it"], ["u", "d", "z", "cpz", "r"]),
    ("iq", ["it", "q"], ["u", "d", "z", "r"]),
    ("is", ["it", "reg"], ["pctr", "z"]),
    ("iqs", ["it", "q", "reg"], ["pctr", "z"]),
]:
    v = pl.len().over(keys).cast(pl.Float32)
    cols = [
        (c(x) - (c(x).sum().over(keys) - c(x)) / (v - 1)).alias(kind + "_" + x) for x in metrics
    ]
    r = r.hstack(df.select(cols).filter(use).fill_nan(None))

for kind, keys in [("q", ["q"]), ("tt", ["tt"])]:
    z = df.select(
        (p - p.median().over(keys)).alias(kind + "_pd"),
        (p - p.median().over(keys)).abs().alias(kind + "_pabs"),
        p.std().over(keys).alias(kind + "_pstd"),
        (c("a") - c("a").mean().over(keys)).alias(kind + "_ad"),
    )
    r = r.hstack(z.filter(use))

del df

for x in ["z", "r", "d", "u"]:
    r = r.with_columns(
        (sel[x] - r["i_" + x].fill_null(0) * 0.55).alias("adj_" + x),
        (sel[x] - r["iq_" + x].fill_null(0) * 0.55).alias("adjq_" + x),
    )

r = r.hstack(sel.select("p", "it", "a", "z", "b", "n", "q", "pctr", "tt", "r")).with_columns(
    skew=pc.skew().over(g),
    pc_mid=pc - pc.median().over([g, "b"]),
    pc_price=c("z") - c("z").mean().over([g, c("p").round(0)]),
    pc_age=c("z") - c("z").mean().over([g, c("a").round(0)]),
    dis_price=(p - p.mean().over(g)) / p.std().over(g),
    outl=(pc - pc.median().over(g))
    / (pc.quantile(0.75).over(g) - pc.quantile(0.25).over(g) + 0.001),
)
r = r.with_columns(
    (c("z") - 0.25 * c("dis_price")).alias("pv"),
    (c("z") - 0.25 * (c("a") - c("a").mean().over(g))).alias("av"),
)

for name in ["iq_z", "i_z", "is_pctr", "iqs_pctr"]:
    r = r.with_columns(
        (c("z") + c(name).fill_null(0) * (0.9 if name.endswith("_z") else 24)).alias("comb_" + name)
    )
r = r.with_columns(
    *[
        c(n).rank("average", descending=True).over(g).alias(n + "_rk")
        for n in [
            "pv",
            "av",
            "zb",
            "zmix",
            "comb_i_z",
            "comb_iq_z",
            "comb_iqs_pctr",
        ]
    ]
)

r = r.drop("g", "day", "p", "it", "a", "z", "b", "n", "q", "pctr", "tt", "r")
r[:ntrain].write_parquet("ctx_train.parquet")
r[ntrain:].write_parquet("ctx_test.parquet")
