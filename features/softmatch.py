import gc
import sys

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Prefix
from text_features import alias, tr

c = pl.col


def get(f, field):
    s = (
        pl.scan_parquet(f + ".parquet")
        .select(
            c(field)
            .str.to_lowercase()
            .str.replace_all("ё", "е")
            .str.extract_all("[а-яa-z]+|[0-9]+")
            .alias("words")
        )
        .collect()
    )
    return s


def vocab():
    counts = []
    for f in ["test", "train"]:
        for field in ["title", "query"]:
            df = get(f, field)
            if field == "query":
                df = df.unique()
            counts.append(df.explode("words", empty_as_null=True).group_by("words").len())
            del df
    dic = (
        pl.concat(counts)
        .group_by("words")
        .agg(c("len").sum())
        .with_columns(c("words").fill_null(""))
        .sort("words")
    )
    dic.write_parquet("vocab.parquet")
    return dic


def tokenize(f, col, voc, use):
    words = (
        get(f, col)
        .filter(pl.Series(use))
        .with_row_index("idx")
        .explode("words", empty_as_null=True)
        .with_columns(c("words").fill_null("").cast(voc).to_physical())
    )
    v = words["words"].to_numpy()
    idx = np.r_[0, np.bincount(words["idx"].to_numpy()).cumsum()].astype("int32")
    return (v, idx)


def norm(w):
    s = alias.get(w, w.translate(tr).replace("_", ""))
    return (
        s.replace("ph", "f")
        .replace("shch", "sh")
        .replace("sch", "sh")
        .replace("ya", "a")
        .replace("ck", "k")
        .replace("c", "k")
        .replace("w", "v")
        .replace("y", "i")
    )


def prep(f, dic):
    voc = pl.Enum(dic["words"])
    use = np.load("use_" + f + ".npy")
    tv, ti = tokenize(f, "title", voc, use)
    qv, qi = tokenize(f, "query", voc, use)
    meta = pl.read_parquet(
        "feat_" + f + ".parquet",
        columns=["gid", "price", "pctr", "age", "size", "vsuser", "seen"],
    )
    g = meta["gid"].to_numpy()
    assert len(ti) == len(g) + 1 and len(qi) == len(ti)
    w = dic["words"].to_list()
    stop = {
        "для",
        "с",
        "в",
        "на",
        "к",
        "и",
        "от",
        "под",
        "по",
        "за",
        "из",
        "у",
        "со",
        "а",
        "во",
        "или",
        "все",
        "до",
        "при",
        "над",
        "без",
        "",
    }
    normw = np.array([norm(x) for x in w], object)
    idf = np.clip(np.log(2000000 / (dic["len"].to_numpy() + 40)), 1, 10).astype("float32")
    idf *= np.array(
        [0.06 if x in stop else 0.65 if len(x) == 1 and (not x.isdigit()) else 1 for x in w],
        np.float32,
    )
    digit = np.array([x.isdigit() for x in w], dtype=bool)
    ln = np.array([len(x) for x in normw], np.float32)
    raw = []
    for a in range(0, len(g), 60000):
        b = min(len(g), a + 60000)
        qlen = np.diff(qi[a : b + 1])
        tlen = np.diff(ti[a : b + 1])
        q = qv[qi[a] : qi[b]]
        tt = tv[ti[a] : ti[b]]
        start = qi[a:b] - qi[a]
        tstart = ti[a:b] - ti[a]
        count = np.repeat(tlen, qlen)
        low = count.cumsum() - count
        idx = (np.arange(count.sum()) + np.repeat(np.repeat(tstart, qlen) - low, count)).astype(
            "int32"
        )
        Q = np.repeat(q, count)
        T = tt[idx]
        left = normw[Q]
        right = normw[T]
        score = process.cpdist(left, right, scorer=fuzz.ratio, dtype=np.float32) * 0.01
        prefix = process.cpdist(left, right, scorer=Prefix.similarity, dtype=np.float32)
        L = ln[Q]
        R = ln[T]
        prefscore = np.minimum(1, prefix / np.maximum(np.maximum(L, R) - 1.5, 2))
        soft = np.maximum(score, np.where(prefix >= 3, prefscore * 0.97, 0))
        sim = np.where(
            digit[Q] | digit[T],
            np.where(Q == T, 1, 0),
            np.maximum(0, (soft - 0.45) / 0.55),
        ).astype(np.float32)
        best = np.maximum.reduceat(sim, low)
        tbest = np.zeros(len(tt), np.float32)
        np.maximum.at(tbest, idx, sim)
        wt = idf[q]
        pos = np.arange(len(tt)) - np.repeat(tstart, tlen)

        def sumq(x):
            return np.add.reduceat(x, start)

        def sumt(x):
            return np.add.reduceat(x, tstart)

        def mw(x, ww=wt):
            return sumq(x * ww) / np.maximum(0.05, sumq(ww))

        def mt(x):
            return sumt(x * idf[tt]) / sumt(idf[tt])

        def peak(x):
            return np.maximum.reduceat(x, start)

        maxweight = np.maximum.reduceat(wt, start)
        fw = mw(best)
        bw = mt(tbest)
        numfail = sumq((digit[q] & (best < 0.5)).astype("float32"))
        numextra = sumt((digit[tt] & (tbest < 0.5)).astype("float32"))
        getfirst = np.maximum.reduceat(sim / (1 + 0.18 * pos[idx]), low)
        r = {
            "recall": fw,
            "prec": bw,
            "f1": 2 * fw * bw / (fw + bw + 0.001),
            "sf": fw * 0.78 + bw * 0.22,
            "strict": mw(best**3),
            "worst": np.minimum.reduceat(best + np.where(wt < 1, 1, 0), start),
            "strong": mw(best, (wt == np.repeat(maxweight, qlen)) * wt),
            "missing": peak(wt * (1 - best)),
            "first": mw(getfirst),
            "numconf": numfail * (1 + np.minimum(1, numextra)),
            "numextra": numextra,
            "bm": sumq(wt * best**2) / (1 + 0.085 * tlen),
            "extra": sumt(idf[tt] * (1 - tbest)) / (1 + tlen),
            "nonnum": mw(best, wt * ~digit[q]),
            "mtail": mt(tbest**2),
            "rarity": sumt(idf[tt]) / tlen,
        }
        raw.append(pl.DataFrame(r).select(pl.all().cast(pl.Float32).name.prefix("mt_")))
    out = pl.concat(raw).hstack(meta)
    score = c("mt_sf") * 0.56 + c("mt_recall") * 0.29 + c("mt_first") * 0.15
    out = out.with_columns(
        mt_best=score.max().over("gid") - score,
        mt_weight=(score * 7).exp(),
        lp=c("price").log1p(),
    )
    wgt = c("mt_weight")
    group = lambda x: (x * wgt).sum().over("gid") / wgt.sum().over("gid")
    out = out.with_columns(
        mt_rprice=c("lp") - group(c("lp")),
        mt_dprice=(c("lp") - group(c("lp"))).abs(),
        mt_rpctr=c("pctr") - group(c("pctr")),
        mt_rage=c("age").log1p() - group(c("age").log1p()),
    )
    expr = []
    for col in ["mt_recall", "mt_sf", "mt_f1", "mt_first", "mt_bm", "mt_prec", "mt_nonnum"]:
        x = c(col)
        expr.extend(
            [
                (x - x.mean().over("gid")).alias(col + "_delta"),
                x.rank("average", descending=True).over("gid").alias(col + "_rank"),
            ]
        )
    out = out.with_columns(expr).select(c("^mt_.*$")).drop("mt_weight")
    out.write_parquet("softmatch_" + f + ".parquet")


if __name__ == "__main__":
    dic = vocab()
    for s in sys.argv[1:] or ("train", "test"):
        prep(s, dic)
        gc.collect()
