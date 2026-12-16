import re
import sys
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import polars as pl
from rapidfuzz import fuzz

t0 = time.time()
split = re.compile(r"[a-zа-яё]+|[0-9]+")
tr = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e u ya".split(),
        )
    )
)
alias = dict(
    iphone="aifon",
    apple="epl",
    macbook="makbuk",
    ipad="aipad",
    playstation="ps",
    плейстейшен="ps",
    плейстейшн="ps",
    xiaomi="syaomi",
    сяоми="syaomi",
    ксиаоми="syaomi",
    redmi="redmi",
    galaxy="galaksi",
    самсунг="samsung",
    sony="soni",
    hyundai="hendai",
    хендай="hendai",
    хендаи="hendai",
    хундай="hendai",
    хенде="hendai",
    хендэ="hendai",
    киа="kia",
    ниссан="nissan",
    chevrolet="shevrole",
    renault="reno",
    toyota="toiota",
    фольксваген="vw",
    volkswagen="vw",
    mercedes="mersedes",
    bmw="bmv",
    huawei="huavei",
    honor="honor",
    nike="naik",
    найк="naik",
    max="maks",
    plus="plyus",
    s="s",
    с="s",
    x="x",
    х="x",
    р="r",
    у="u",
    е="e",
    оригинал="original",
    бу="bu",
    гб="gb",
    rtx="rtx",
)


@lru_cache(maxsize=125000)
def fold(w):
    s = alias.get(w, w.translate(tr).replace("_", ""))
    return s[:4] if len(s) > 4 and not w.isdigit() else s


def textfeat(q, ts):
    nq = len(ts)
    qs = split.findall(q)
    qq = " ".join(qs)
    qset = set(qs)
    qw = list(
        dict.fromkeys(
            fold(w) for w in qs if w not in ("для", "на", "и", "в", "с", "по") or len(qs) == 1
        )
    )
    if not qw:
        qw = ["#"]
    nums = set(w for w in qw if w.isdigit())
    q3 = set(qq[i : i + 3] for i in range(len(qq) - 2))
    ts0 = [split.findall(x) for x in ts]
    words = [set(fold(w) for w in tt) for tt in ts0]
    freq = Counter(w for ww in words for w in ww)
    weights = {w: (1 - freq[w] / nq) ** 0.65 + 0.12 for w in qw}
    qweight = sum(weights.values())
    result = []
    ql = max(1, len(qw))
    for raw, tt, ww in zip(ts, ts0, words):
        ss = " ".join(tt)
        wset = set(tt)
        hit = qset & wset
        stem = ww.intersection(qw)
        ht = nums & ww
        wt = sum(weights[w] for w in stem)
        dig = sum(w.isdigit() for w in tt)
        rel = sum(freq[w] - 1 for w in ww)
        t3 = set(ss[i : i + 3] for i in range(len(ss) - 2))
        m3 = len(t3 & q3)
        score = fuzz.ratio(qq, ss) * 0.01
        part = fuzz.partial_ratio(qq, ss) * 0.01
        sort = fuzz.token_sort_ratio(qq, ss) * 0.01
        subset = fuzz.token_set_ratio(qq, ss) * 0.01
        pos = ss.find(qq)
        result.append(
            (
                len(raw),
                len(tt),
                dig,
                len(qs),
                len(q),
                len(nums),
                len(hit) / max(1, len(qset)),
                len(hit) / max(1, len(wset)),
                len(stem) / ql,
                len(stem) / max(1, len(ww)),
                wt / qweight,
                len(ht) / max(1, len(nums)),
                len(nums) - len(ht),
                qw[0] in ww,
                qw[-1] in ww,
                score,
                part,
                sort,
                subset,
                m3 / max(1, len(q3)),
                m3 / max(1, len(t3)),
                pos if pos >= 0 else 200,
                rel / max(1, (nq - 1) * len(ww)),
                sum(freq[w] == 1 for w in ww) / max(1, len(ww)),
                sum(freq[w] - 1 for w in ww if w not in stem) / max(1, (nq - 1) * len(ww - stem)),
                len(ss) / max(1, len(qq)),
                int("оригинал" in raw),
                int("новы" in raw or "новая" in raw),
                int("комплект" in raw or "набор" in raw),
            )
        )
    return result


names = "len_t nt digits nq len_q nqdig hit_q hit_t stem_q stem_t match_idf match_num missed_num first_hit last_hit ratio partial sorted_ratio subset tri_q tri_t position central rare_w central_rest lent_q orig new set".split()


def main(file):
    use = np.load("use_" + file + ".npy")
    df = (
        pl.scan_parquet(file + ".parquet")
        .select(pl.col("query").str.to_lowercase(), pl.col("title").str.to_lowercase())
        .collect()
        .filter(use)
    )
    assert len(df) == sum(use.tolist())
    m = pl.read_parquet("meta_" + file + ".parquet", columns=["gid"])
    gid = m["gid"].to_numpy()
    idx = np.r_[0, np.flatnonzero(gid[1:] != gid[:-1]) + 1, len(gid)]
    out = np.empty((len(df), len(names)), dtype=np.float32)
    print(file, df.shape, idx.shape, time.time() - t0, flush=True)
    for start in range(0, len(idx) - 1, 1500):
        a, b = idx[start], idx[min(start + 1500, len(idx) - 1)]
        ts = df["title"][int(a) : int(b)].to_list()
        queries = df["query"][int(a) : int(b)].to_list()
        for i, j in zip(idx[start : start + 1500], idx[start + 1 : start + 1501]):
            out[i:j] = textfeat(queries[i - a], ts[i - a : j - a])
        if start % 6000 == 0:
            print(start, b, time.time() - t0, flush=True)
    x = pl.DataFrame(out, schema=names, orient="row")
    x.write_parquet("txt_" + file + ".parquet")
    print(file, "done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
