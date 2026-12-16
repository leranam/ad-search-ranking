import sys
from collections import Counter
from functools import lru_cache

import numpy as np
import polars as pl
from text_features import fold, split

c = pl.col


@lru_cache(maxsize=60000)
def words(text):
    return frozenset(
        (
            fold(w)
            for w in split.findall(text)
            if w
            not in (
                "для",
                "на",
                "и",
                "в",
                "с",
                "по",
                "к",
                "из",
                "или",
            )
        )
    )


names = "nq prev_delay next_delay prev_cover next_cover prev_add next_add prev_remove next_remove num_match weighted best_add prev_overlap next_overlap prev_pc next_pc price_dist central same_title dwell".split()


def stable_mode(column, seed):
    modes = c(column).drop_nulls().mode().sort()
    return modes.sort_by(modes.hash(seed)).first()


def extract(batch):
    g = batch["g"].to_numpy()
    starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    prof = batch.group_by("g", maintain_order=True).agg(
        c("v", "loc", "q").first(),
        stable_mode("prof", 5),
        stable_mode("h", 63),
        c("p").median(),
        c("use").first(),
    )
    assert np.array_equal(prof["g"].to_numpy(), g[starts[:-1]])
    key = prof["prof"].to_list()
    hours = prof["h"].to_numpy().astype("float64") * 3600
    queries = prof["q"].to_list()
    enabled = prof["use"].to_numpy()
    med = prof["p"].to_numpy()
    tmp = {}
    for j, k in enumerate(key):
        if k is not None and np.isfinite(hours[j]):
            tmp.setdefault(k, []).append(j)
    out = np.full((len(batch), len(names)), np.nan, dtype="float32")
    prices = batch["p"].to_numpy()
    ids = batch["i"].to_numpy()
    pctr = batch["pc"].to_numpy()
    titles = batch["title"]
    for seq in tmp.values():
        if len(seq) < 2 or not any((enabled[j] for j in seq)):
            continue
        seq.sort(key=lambda j: hours[j])
        multi = len(set((queries[j] for j in seq)))
        for r, j in enumerate(seq):
            if not enabled[j]:
                continue
            i0, i1 = starts[j : j + 2]
            out[i0:i1, 0] = multi
            if r + 1 < len(seq):
                out[i0:i1, 19] = hours[seq[r + 1]] - hours[j]
        if multi < 2:
            continue
        wordlists = {}
        querywords = {}
        seenitems = {}
        for j in seq:
            i0, i1 = starts[j : j + 2]
            ts = titles[int(i0) : int(i1)].to_list()
            wordlists[j] = [words(x) for x in ts]
            querywords[j] = words(queries[j])
            seenitems[j] = {ids[k]: pctr[k] for k in range(i0, i1)}
        for r, j in enumerate(seq):
            if not enabled[j]:
                continue
            curr = querywords[j]
            i0, i1 = starts[j : j + 2]
            near = []
            limit = 5400 if len(seq) < 35 else 1800
            for step in (1, -1):
                qset = set()
                k = r + step
                while 0 <= k < len(seq) and len(qset) < 3:
                    u = seq[k]
                    dt = abs(hours[u] - hours[j])
                    if dt > limit:
                        break
                    if queries[u] != queries[j] and queries[u] not in qset:
                        qset.add(queries[u])
                        near.append((u, step, dt, len(qset)))
                    k += step
            if not near:
                continue
            weights = Counter()
            numbers = Counter()
            common = Counter()
            dup = set()
            wsum = 0
            ptotal = 0
            addsets = []
            for u, step, dt, depth in near:
                other = querywords[u]
                add = other - curr
                remove = curr - other
                w = 1 / (1 + dt / 180) / depth
                wsum += w
                ptotal += med[u] * w
                for term in other:
                    weights[term] += w / max(1, len(other))
                    if term.isdigit():
                        numbers[term] += w
                if add:
                    addsets.append((add, w / len(add)))
                if depth != 1:
                    continue
                off = int(step == 1)
                out[i0:i1, 1 + off] = dt
                target = seenitems[u]
                ww = wordlists[u]
                dup.update(ww)
                freqs = Counter((v for title in ww for v in title))
                for token, f in freqs.items():
                    common[token] += w * f / len(ww)
                for k, tt in enumerate(wordlists[j], start=i0):
                    out[k, 3 + off] = len(tt & other) / max(1, len(other))
                    if add:
                        out[k, 5 + off] = len(tt & add) / len(add)
                    if remove:
                        out[k, 7 + off] = len(tt & remove) / len(remove)
                    pc = target.get(ids[k])
                    out[k, 12 + off] = int(pc is not None)
                    if pc is not None:
                        out[k, 14 + off] = pc - pctr[k]
            numweight = sum(numbers.values())
            out[i0:i1, 16] = np.abs(prices[i0:i1] - ptotal / wsum)
            for k, tt in enumerate(wordlists[j], start=i0):
                if numweight > 0:
                    out[k, 9] = sum((numbers[v] for v in tt)) / numweight
                out[k, 10] = sum((weights[v] for v in tt)) / wsum
                if addsets:
                    out[k, 11] = max((len(tt & aa) * ww for aa, ww in addsets))
                out[k, 17] = sum((common[v] for v in tt)) / max(1, len(tt)) / wsum
                out[k, 18] = int(tt in dup)
    use = batch["use"].to_numpy()
    return pl.DataFrame(out[use], schema=["ses_" + f for f in names], orient="row").with_columns(
        batch["row"].filter(batch["use"])
    )


def run(s):
    use = np.load("use_" + s + ".npy")
    f = pl.scan_parquet(s + ".parquet").with_row_index("row")
    pieces = []
    for day in range(5) if s == "train" else range(8, 13):
        sub = (
            f.filter(c("day") == day)
            .select(
                "row",
                c("search_id").rle_id().alias("g"),
                c("item_id").hash().alias("i"),
                c("pctr").alias("pc"),
                c("price").log1p().alias("p"),
                c("query").str.to_lowercase().alias("q"),
                c("title").str.to_lowercase(),
                c("location_id").alias("loc"),
                c("user_views_7d").alias("v"),
                c("user_logcat_hours_since_view").alias("h"),
                pl.when(c("user_logcat_views_7d") > 0)
                .then(
                    pl.struct(
                        "location_id",
                        "user_views_7d",
                        "user_logcat_views_7d",
                        "user_logcat_median_view_price_7d",
                    ).hash()
                )
                .otherwise(None)
                .alias("prof"),
            )
            .collect()
        )
        sub = sub.with_columns(pl.Series("use", use[sub["row"].to_numpy()]))
        part = extract(sub)
        pieces.append(part)
        del sub
    df = pl.concat(pieces).sort("row")
    assert np.array_equal(df["row"].to_numpy(), np.flatnonzero(use))
    df = df.drop("row").select(pl.all().fill_nan(None))
    df.write_parquet("session_" + s + ".parquet")


if __name__ == "__main__":
    for s in sys.argv[1:] or ("test", "train"):
        run(s)
