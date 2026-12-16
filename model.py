import argparse
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

BASE_FEATURES = """
    category regime pctr pctr_rank pctr_pct pc_ratio pc_z pc_diff pc_max_r
    pc_max_d pc_maxmin pc_cv pcmean pcstd pcmed pcmax pctr_near subpc subpcr
    subbucket localpc size price price_pct price_rank pd pdabs pdz preliqr
    pmed pstd samep lp_near text_price age age_pct age_rank a_nearrel age_near
    ad amind astd samet tpc vu_abs vu_abs_pct preld vsuser seen seen_h
    seen_cnt v uviews ushare ulast userbudget umed repeat_diffq repeat_diff
    f_item nq_item f_itemq q_support f_localq f_query f_title f_titleq len_t
    len_t_delta len_t_rank nq len_q digits symbols large lat match_idf
    match_idf_delta match_idf_bestd match_idf_rank stem_q stem_q_rank stem_t
    hit_q hit_t sorted_ratio sorted_ratio_rank subset tri_q tri_q_rank tri_t
    partial missed_num match_num central central_rank central_rest blend_text
    blend_text_rank blend_text_delta blend_text_bestd blend_text_mean ratio
    position cpz bpz zmix bfrac bratio comb_i_z comb_iq_z comb_iqs_pctr i_z
    iq_z is_pctr iqs_pctr i_u iq_u i_d iq_d q_pd tt_pd q_pabs pc_price pc_age
    outl sem_pmi sem_pmi_delta sem_pmi_rank sem_pmi_min sem_dice sem_dice_min
    sem_dice_delta sem_dice_rank sem_recall sem_recall_delta sem_prec
    sem_prec_delta sem_td sem_td_delta sem_fmin sem_favg sem_rare
""".split()

SKIP_SECOND = set(
    """
    pc_maxmin pcmed pcmax samep amind astd tpc v ulast f_title f_titleq
    f_localq repeat_diffq repeat_diff nq_item f_itemq len_q digits symbols
    stem_q hit_q hit_t subset tri_t ratio position central_rest i_u i_d iq_u
    iq_d comb_i_z comb_iq_z comb_iqs_pctr sem_recall sem_prec subpcr
    sem_pmi_min sem_dice_min
""".split()
)

PARAMS = dict(
    eval_at=[10],
    num_leaves=16,
    min_data_in_leaf=240,
    lambda_l2=4.0,
    min_gain_to_split=0.015,
    feature_fraction=0.76,
    max_bin=110,
    seed=43,
    verbosity=-1,
    num_threads=6,
    force_col_wise=True,
    lambdarank_truncation_level=13,
)


def feature_set(index, split):
    features = BASE_FEATURES.copy()
    extra = ["pcnew", "pers"]
    if index == 2:
        features = [name for name in features if name not in SKIP_SECOND]
        extra.extend(["session", "softmatch", f"wte{split}"])
    for prefix in extra:
        features.extend(pl.read_parquet_schema(f"{prefix}_train.parquet").keys())
    return ["feat", "ctx", "assoc"] + extra, features


def matrix(part, tables, features, mask=None):
    frames = [pl.scan_parquet(f"{prefix}_{part}.parquet") for prefix in tables]
    frame = pl.concat(frames, how="horizontal").select(features)
    if mask is not None:
        frame = frame.filter(pl.Series(mask))
    return frame.select(pl.all().cast(pl.Float32)).collect().to_numpy(order="fortran")


def group_sizes(groups):
    boundaries = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    return np.diff(np.r_[0, boundaries, len(groups)]).astype("int32")


def dcg(groups, labels, scores):
    sizes = group_sizes(groups)
    starts = sizes.cumsum() - sizes
    order = np.lexsort((-scores, groups))
    discounts = np.zeros(max(10, sizes.max()))
    discounts[:10] = 1 / np.log2(2 + np.arange(10))
    ranks = np.arange(len(labels)) - np.repeat(starts, sizes)
    return np.add.reduceat(labels[order] * discounts[ranks], starts)


def softmax_objective(groups, labels, weights):
    sizes = group_sizes(groups)
    starts = sizes.cumsum() - sizes
    ideal = dcg(groups, labels, labels)
    target = labels / np.repeat(ideal, sizes)
    scale = np.repeat(np.add.reduceat(target, starts), sizes)

    def objective(scores, dataset):
        exponent = np.exp(scores)
        p = exponent / np.repeat(np.add.reduceat(exponent, starts), sizes)
        gradient = (scale * p - target) * weights
        hessian = scale * p * (1 - p) * weights
        return gradient, hessian

    return objective


def train(index, tables, features, days, groups, labels, mask):
    validate = not mask.all()
    g, y = groups[mask], labels[mask]
    weights = np.where(days[mask] >= 3, 1.6, 1.0).astype("float32")
    params = dict(PARAMS, metric="ndcg" if validate else "None")
    if index == 1:
        objective = softmax_objective(g, y, weights)
        params.update(learning_rate=0.095, label_gain=[0, 1, 2, 3])
        rounds = 144
    else:
        objective = "rank_xendcg"
        y = np.minimum(y, 2)
        params.update(learning_rate=0.102, label_gain=[0, 1, 3, 7])
        rounds = 157

    training = lgb.Dataset(
        matrix("train", tables, features, mask),
        label=y,
        group=group_sizes(g),
        weight=weights if index == 2 else None,
        feature_name=features,
        params=params,
    )
    training.construct()
    gc.collect()
    validation = []
    if validate:
        valid_labels = labels[~mask]
        validation.append(
            lgb.Dataset(
                matrix("train", tables, features, ~mask),
                label=np.minimum(valid_labels, 2) if index == 2 else valid_labels,
                group=group_sizes(groups[~mask]),
                feature_name=features,
                reference=training,
            )
        )
    return lgb.train(
        dict(params, objective=objective),
        training,
        num_boost_round=rounds,
        valid_sets=validation,
        callbacks=[lgb.log_evaluation(30)],
    )


def run(split, pretrained=None):
    meta = pl.read_parquet("feat_train.parquet", columns=["day", "gid", "y"])
    days, groups, labels = (meta[key].to_numpy() for key in ("day", "gid", "y"))
    mask = days < split
    ensemble = 0.0
    for index, weight in [(1, 0.35), (2, 0.65)]:
        tables, features = feature_set(index, split)
        print(f"Модель {index}, признаков {len(features)}", flush=True)
        name = f"model{index}.lgb"
        if pretrained is None:
            model = train(index, tables, features, days, groups, labels, mask)
            if split == 5:
                model.save_model(name)
        else:
            model = lgb.Booster(model_file=str(pretrained / name))
        if features != model.feature_name():
            raise ValueError(f"Порядок признаков отличается от {name}")
        if split == 4:
            x = matrix("train", tables, features, ~mask)
        else:
            x = matrix("test", tables, features)
        prediction = model.predict(x, num_threads=PARAMS["num_threads"])
        ensemble += weight * (prediction / prediction.std())
        del model, x
        gc.collect()

    if split == 4:
        g, y = groups[~mask], labels[~mask]
        ideal = dcg(g, y, y)
        valid = ideal > 0
        ndcg = np.mean(dcg(g, y, ensemble)[valid] / ideal[valid])
        print(f"День 4, выдач {valid.sum()}, NDCG@10 = {ndcg:.8f}", flush=True)
    else:
        keys = ["search_id", "item_id"]
        test = pl.read_parquet("test.parquet", columns=keys)
        sample = pl.read_csv("sample_submission.csv", columns=keys)
        if not sample.equals(test):
            raise ValueError("Пары в шаблоне и тесте не совпадают по составу или порядку")
        if len(ensemble) != len(test) or not np.isfinite(ensemble).all():
            raise ValueError("Для каждой пары нужен один конечный прогноз")
        result = sample.with_columns(pl.Series("score", ensemble))
        result.write_csv("submission.csv", float_precision=14)
        print(f"В submission.csv записано {len(result)} прогнозов", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--validate", action="store_true", help="Сначала проверить на дне 4")
    options.add_argument("--pretrained", type=Path, help="Каталог с model1.lgb и model2.lgb")
    args = parser.parse_args()
    if args.validate:
        run(4)
    run(5, args.pretrained)
