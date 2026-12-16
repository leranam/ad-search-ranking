import gc
import sys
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


def near(v, g):
    o = np.lexsort((v, g))
    s = v[o]
    m = g[o]
    d = np.where(m[1:] == m[:-1], np.diff(s), np.inf)
    nxt = np.r_[d, np.inf]
    prev = np.r_[np.inf, d]
    arg = np.empty_like(o)
    arg[o] = np.arange(len(o))
    return np.minimum(nxt, prev)[arg], prev[arg], nxt[arg]


def make(file):
    u = pl.Series(np.load("use_" + file + ".npy"))
    a = (
        pl.scan_parquet(file + ".parquet")
        .select(
            pl.exclude("item_id", "day", "target", "query", "location_id"),
            c("location_id").alias("loc"),
            c("search_id").rle_id().alias("orig"),
        )
        .collect()
        .filter(u)
    )
    m = pl.read_parquet("meta_" + file + ".parquet")
    assert (
        (a["orig"].to_numpy() == m["gid"].to_numpy() - m["gid"][0]).all()
        if file == "test"
        else (a["orig"] == m["gid"]).all()
    )
    assert a["search_id"].is_sorted()
    a = a.drop("search_id", "orig").hstack(m).hstack(pl.read_parquet("txt_" + file + ".parquet"))
    del m
    a = a.rename(
        {
            "price_vs_user_logcat_median_7d": "vsuser",
            "user_logcat_median_view_price_7d": "umed",
            "item_age_days": "age",
            "user_item_views_7d": "seen",
            "user_logcat_view_share_7d": "ushare",
            "user_logcat_hours_since_view": "ulast",
            "user_logcat_views_7d": "uviews",
            "user_item_hours_since_view": "seen_h",
            "user_views_7d": "v",
        }
    )
    log("loaded", file, a.shape)
    p = c("price")
    lp = c("lp")
    pc = c("pctr")
    age = c("age")
    g = "gid"
    sty = c("title")
    a = a.with_columns(
        tid=sty.str.to_lowercase().hash(),
        large=sty.str.count_matches("[А-ЯA-Z]") / (c("len_t") + 1),
        lat=sty.str.count_matches("[a-zA-Z]") / (c("len_t") + 1),
        symbols=sty.str.count_matches("[^a-zA-Z0-9а-яА-ЯёЁ ]"),
        start_num=sty.str.contains("^[0-9]"),
        regime=(c("day") >= 3),
        size=pl.len().over(g),
        lp=p.log1p(),
        la=age.log1p(),
        pzero=(p == 0),
        p100=(p % 100 == 0),
        p1000=(p % 1000 == 0),
        p9=(p % 10 == 9),
        p99=(p % 100 == 99),
        p10=(p % 10 == 0),
        pdisc=(p % 1000) / 1000,
        vu_abs=c("vsuser").abs(),
        recent=c("seen_h") < 24,
        seen_share=c("seen") / (1 + c("v")),
        plogit=((pc + 0.001) / (1.001 - pc)).log(),
        bucket=pc > 0.165,
        freq_rel=c("f_itemq") / c("f_item"),
        freq_title_rel=c("f_titleq") / c("f_title"),
        q_support=c("f_itemq") / c("f_localq"),
        other_q=c("f_item") - c("f_itemq"),
        repeat_diff=pc - c("p_item"),
        repeat_diffq=pc - c("p_itemq"),
        repeat_dt=pc - c("p_title"),
        repeat_dtq=pc - c("p_titleq"),
        sameintent=c("f_itemq") / c("f_query"),
        spec=c("nq_item") / c("f_item"),
    ).drop("title")
    a = a.with_columns(
        samep=pl.len().over([g, "price"]),
        samet=pl.len().over([g, "tid"]),
        near_age_count=pl.len().over([g, age.floor()]),
        tpr=lp - lp.mean().over([g, "tid"]),
        tpc=pc - pc.mean().over([g, "tid"]),
        tage=c("la") - c("la").mean().over([g, "tid"]),
        subnum=pl.len().over([g, "uviews", "umed"]),
        subbucket=pl.len().over([g, "bucket"]),
        subpc=pc - pc.mean().over([g, "bucket"]),
        subpcr=pc.rank("average", descending=True).over([g, "bucket"]),
        ppuser=c("vsuser").abs().rank("average").over(g),
        pmed=lp.median().over(g),
        pp75=lp.quantile(0.75).over(g),
        pp25=lp.quantile(0.25).over(g),
        pcmax=pc.max().over(g),
        pcmed=pc.median().over(g),
        pcmin=pc.min().over(g),
        pcmean=pc.mean().over(g),
        pcstd=pc.std().over(g),
        pstd=lp.std().over(g),
        amin=age.min().over(g),
        amed=c("la").median().over(g),
        astd=c("la").std().over(g),
        pcuser=pc - pc.mean().over([g, "uviews", "umed"]),
        u_r=c("uviews").rank("min", descending=True).over(g),
        seen_cnt=(c("seen") > 0).sum().over(g),
        seen_max=c("seen").max().over(g),
    ).drop("tid")
    log("basic", a.shape)
    a = a.with_columns(
        pc_diff=pc - c("pcmean"),
        pc_ratio=pc / (c("pcmean") + 0.00001),
        pc_median=pc - c("pcmed"),
        pc_z=(pc - c("pcmean")) / (c("pcstd") + 1e-5),
        pc_max_d=pc - c("pcmax"),
        pc_max_r=pc / (c("pcmax") + 1e-5),
        pc_spread=c("pcmax") - c("pcmin"),
        pc_maxmin=(pc - c("pcmin")) / (c("pcmax") - c("pcmin") + 1e-5),
        pc_cv=c("pcstd") / (c("pcmean") + 1e-5),
        pd=lp - c("pmed"),
        pdabs=(lp - c("pmed")).abs(),
        pdz=(lp - c("pmed")) / (c("pstd") + 0.01),
        preliqr=(lp - c("pmed")) / (c("pp75") - c("pp25") + 0.01),
        preld=c("vsuser").abs() - (lp - c("pmed")).abs(),
        userbudget=c("umed").log1p() - c("pmed"),
        ad=c("la") - c("amed"),
        amind=c("la") - c("amin").log1p(),
        p10k=(p % 10000 == 0),
        seen_recent=c("seen") / (c("seen_h") + 2),
        samep_pc=pc - pc.mean().over([g, "price"]),
        samep_age=c("la") - c("la").mean().over([g, "price"]),
        samep_pcr=pc.rank("min", descending=True).over([g, "price"]),
        npairs=c("samet") / c("size"),
        blend_text=(c("stem_q") + c("sorted_ratio") + c("partial") + c("tri_q") + c("match_idf"))
        * 0.2,
    )
    expr = []
    for n in [
        "age",
        "price",
        "pctr",
        "vu_abs",
        "pdabs",
        "len_t",
        "central",
        "match_idf",
        "stem_q",
        "sorted_ratio",
        "ratio",
        "tri_q",
        "partial",
        "blend_text",
        "f_item",
        "f_itemq",
        "nq_item",
    ]:
        x = c(n)
        desc = n not in ("age", "price", "pdabs", "vu_abs")
        rank = x.rank("average", descending=desc).over(g)
        expr.extend([(rank).alias(n + "_rank"), (x - x.mean().over(g)).alias(n + "_delta")])
        if n in ("pctr", "price", "age", "vu_abs", "blend_text"):
            expr.append((rank / c("size")).alias(n + "_pct"))
        if n in ("match_idf", "blend_text", "sorted_ratio", "stem_q"):
            expr.extend(
                [x.mean().over(g).alias(n + "_mean"), (x - x.max().over(g)).alias(n + "_bestd")]
            )
    a = a.with_columns(expr)
    log("ranks", a.shape)
    for n in ["age", "lp", "pctr"]:
        d, l, r = near(a[n].to_numpy(), a[g].to_numpy())
        a = a.with_columns(
            pl.Series(n + "_near", d).clip(upper_bound=1e6),
            pl.Series(n + "_left", l).clip(upper_bound=1e6),
            pl.Series(n + "_right", r).clip(upper_bound=1e6),
        )
    a = a.with_columns(
        age_cluster=(c("age_near") < 0.015),
        cheap_p=pc / (1 + (c("pd") * 0.25).exp()),
        near_price=c("lp_near") / (c("pstd") + 0.01),
        a_nearrel=c("age_near") / (age + 1),
        pct_age=c("pctr_rank") + c("age_rank") * 0.15,
        pct_txt=c("pctr_rank") + c("blend_text_rank") * 0.65,
        localpc=pc - pc.mean().over([g, (lp * 2).round(0)]),
        text_pc=pc - pc.mean().over([g, "stem_q"]),
        text_price=lp - lp.median().over([g, "stem_q"]),
        text_pcr=pc.rank("min", descending=True).over([g, "stem_q"]),
        text_group=pl.len().over([g, "stem_q"]),
        pc_inprice=pc.rank("min", descending=True).over([g, (lp * 2).round(0)]),
        title_ratio=c("len_t") / (c("len_t").mean().over(g) + 1),
        age_hour=(age * 24) % 24,
    )
    log("saving", a.shape)
    a.write_parquet("feat_" + file + ".parquet", compression="zstd")
    log("done", file)


for file in sys.argv[1:]:
    make(file)
    gc.collect()
