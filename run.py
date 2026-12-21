import argparse, gc, hashlib, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (LOADERS, RAW_TEXT_COLS, encode_split, make_splits,
                  fit_lgbm, fit_xgb, new_xgb, fit_soft_vote, soft_vote_proba,
                  recent_index, MIN_FRAUD_SUB, fit_mlp, fit_senet_bilstm,
                  isotonic, global_tau_star, bayes_rule, TauA,
                  vcrc_threshold, nb_of, nb_mean, dr_at_fpr, prauc, auc,
                  f1_of, miss_rate, venn_abers)

ENGINE_VERSION = "ace-engine-v21 r10 (r9 arithmetic, bit-identical fast paths: compiled Venn-ABERS seam, hoisted band gathers)"
SEEDS = [2026, 42, 7]
C_FP = 5.0
BUDGET = 0.10
N_FOLDS = 4
TOPK = 5
BLEND_T = 0.5


# decision layers
def alert_k(p, a, k, c=C_FP):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return (p * a) >= (k * c * (1 - p))


def make_band_k(p_val, y_val, a_val, lam=0.3, nb=4):
    qs = np.quantile(a_val, np.linspace(0, 1, nb + 1))
    ks = []
    for b in range(nb):
        m_ = (a_val >= qs[b]) & (a_val < qs[b + 1]) if b < nb - 1 else a_val >= qs[b]
        p_b, y_b, a_b = p_val[m_], y_val[m_], a_val[m_]
        pos, neg = y_b == 1, y_b == 0
        best_k, best_v = 1.0, -1e18
        for k in np.arange(0.3, 3.01, 0.15):
            al = alert_k(p_b, a_b, k)
            v = a_b[al & pos].sum() - C_FP * al[neg].sum()
            if v > best_v:
                best_v, best_k = v, k
        ks.append(best_k)
    ks = 1.0 + lam * (np.array(ks) - 1.0)

    def apply(p, a):
        out = np.zeros(len(p), bool)
        for b in range(nb):
            m_ = (a >= qs[b]) & (a < qs[b + 1]) if b < nb - 1 else a >= qs[b]
            out[m_] = alert_k(p[m_], a[m_], ks[b])
        return out
    return apply, ks


def fit_layer(name, p, y, a):
    if name == "bayes":
        return bayes_rule
    if name == "taustar":
        t = global_tau_star(p, y, a, C_FP)
        return lambda pn, an, _t=t: pn >= _t
    if name == "taua":
        return TauA(n_bands=10, min_frauds=30, c_fp=C_FP).fit(p, y, a).decide
    if name == "bandk":
        return make_band_k(p, y, a)[0]
    raise ValueError(name)


LAYER_NAMES = ["bayes", "taustar", "taua", "bandk"]
SIMPLICITY = {"bayes": 0, "taustar": 1, "taua": 2, "bandk": 3,
              "taua20": 4, "taua_mono": 5}


def _recent(ytr, n_rows, tag):
    sub = recent_index(ytr, n_rows)
    if len(sub) > min(n_rows, len(ytr)):
        print(f"[{tag}] recent window completed with earlier training frauds: "
              f"rows={len(sub)} frauds={int(ytr[sub].sum())}", flush=True)
    return sub

# oof predictions
def make_oof(Xtr, ytr, seed, n_est, n_folds=3, fit_window=250000,
             stack_window=150000):
    n = len(ytr)
    edges = np.linspace(0, n, n_folds + 2).astype(int)
    oof_start = int(edges[1])
    nan_prefix = np.full(oof_start, np.nan)
    out = {}
    base = {"lgbm": [], "costwt": [], "xgb": [], "csxgb": [], "stack": []}
    stack_ok = True

    for f in range(1, n_folds + 1):
        fit_hi, pred_lo, pred_hi = int(edges[f]), int(edges[f]), int(edges[f + 1])
        yf = ytr[:fit_hi]
        sub_f = _recent(yf, fit_window, f"oof fit {f}")
        Xfit, yfit = Xtr.iloc[sub_f], yf[sub_f]
        spw_fit = (yfit == 0).sum() / max((yfit == 1).sum(), 1)
        m1 = fit_lgbm(Xfit, yfit, seed, params=dict(n_estimators=n_est))
        p_pred = m1.predict_proba(Xtr.iloc[pred_lo:pred_hi])[:, 1]
        base["lgbm"].append(p_pred)
        del m1
        m2 = fit_lgbm(Xfit, yfit, seed,
                      weights=np.where(yfit == 1, spw_fit, 1.0),
                      params=dict(n_estimators=n_est))
        base["costwt"].append(m2.predict_proba(Xtr.iloc[pred_lo:pred_hi])[:, 1])
        del m2
        m3 = fit_xgb(Xfit, yfit, seed)
        base["xgb"].append(m3.predict_proba(Xtr.iloc[pred_lo:pred_hi])[:, 1])
        del m3
        m4 = fit_xgb(Xfit, yfit, seed,
                     weights=np.where(yfit == 1, spw_fit, 1.0))
        base["csxgb"].append(m4.predict_proba(Xtr.iloc[pred_lo:pred_hi])[:, 1])
        del m4
        gc.collect()
        try:
            sub = _recent(yf, stack_window, f"oof stack {f}")
            members = fit_soft_vote(Xtr.iloc[sub], yf[sub], seed)
            base["stack"].append(soft_vote_proba(members, Xtr.iloc[pred_lo:pred_hi]))
            del members
        except Exception as e:
            print(f"oof stack fold {f} unavailable: {e}", flush=True)
            stack_ok = False
        gc.collect()

    for sn in base:
        if sn == "stack" and not stack_ok:
            continue
        out[sn] = np.concatenate([nan_prefix] + base[sn])
    out["ens2"] = (out["lgbm"] + out["xgb"]) / 2
    out["ens3"] = (out["lgbm"] + out["costwt"] + out["xgb"]) / 3
    out["ens4"] = (out["lgbm"] + out["costwt"] + out["xgb"] + out["csxgb"]) / 4
    out["twostage"] = out["lgbm"].copy()
    return out, oof_start


# forward validation
def _forward_val_scores(p_va, yva, ava):
    n_va = len(yva)
    e = np.linspace(0, n_va, 4).astype(int)
    out = []
    for (a_lo, a_hi, s_lo, s_hi) in [(e[0], e[1], e[1], e[2]),
                                      (e[0], e[2], e[2], e[3])]:
        if s_hi - s_lo < 50:
            continue
        try:
            p_fit_c, p_sc_c = isotonic(p_va[a_lo:a_hi], yva[a_lo:a_hi], p_va[s_lo:s_hi])
            fn = fit_layer("taustar", p_fit_c, yva[a_lo:a_hi], ava[a_lo:a_hi])
            out.append(nb_mean(fn(p_sc_c, ava[s_lo:s_hi]), yva[s_lo:s_hi], ava[s_lo:s_hi], C_FP))
        except Exception as ex:
            print(f"[val-forward] skip block {a_hi}->{s_hi}: {ex}", flush=True)
    return out


def _xval_score(p_raw_va, yva, ava, ln, cap=None):
    n_va = len(yva)
    h = n_va // 2
    if h < 50 or n_va - h < 50:
        return None
    try:
        if ln.endswith("~raw"):
            base_ln = ln[:-4]
            fn = _fit_variant(base_ln, p_raw_va[:h], yva[:h], ava[:h])
            if fn is None:
                return None
            return nb_mean(fn(p_raw_va[h:], ava[h:]), yva[h:], ava[h:], C_FP)
        if ln.endswith("~cap"):
            cap_h = float(np.quantile(ava[:h], 0.99))
            p_f_c, p_s_c = isotonic(p_raw_va[:h], yva[:h], p_raw_va[h:])
            base_ln = ln[:-4]
            fn = _fit_variant(base_ln, p_f_c, yva[:h], np.minimum(ava[:h], cap_h))
            if fn is None:
                return None
            return nb_mean(fn(p_s_c, ava[h:]), yva[h:], ava[h:], C_FP)
        p_f_c, p_s_c = isotonic(p_raw_va[:h], yva[:h], p_raw_va[h:])
        fn = _fit_variant(ln, p_f_c, yva[:h], ava[:h])
        if fn is None:
            return None
        return nb_mean(fn(p_s_c, ava[h:]), yva[h:], ava[h:], C_FP)
    except Exception as ex:
        if os.environ.get("ACE_DEBUG"):
            print(f"[xval] {ln} failed: {ex!r}", flush=True)
        return None


def _fit_variant(name, p, y, a):
    try:
        if name in LAYER_NAMES:
            return fit_layer(name, p, y, a)
        if name == "taua20":
            return TauA(n_bands=20, min_frauds=20, c_fp=C_FP).fit(p, y, a).decide
        if name == "taua_mono":
            return TauA(n_bands=10, min_frauds=30, c_fp=C_FP,
                        monotone=True).fit(p, y, a).decide
    except Exception as ex:
        if os.environ.get("ACE_DEBUG"):
            print(f"[fit-variant] {name} failed: {ex!r}", flush=True)
        return None
    return None


VARIANT_NAMES = list(LAYER_NAMES) + ["taua20", "taua_mono"]


# ace ensemble
def ace_v2_full(streams, ytr, atr, yva, ava, yte, ate, oof_streams=None,
                oof_start=0):
    names = list(streams.keys())
    RAW_LAYERS = ["bayes", "taustar", "taua", "bandk"]
    n_tr = len(ytr)
    n_va = len(yva)
    h = n_va // 2
    use_oof = oof_streams is not None

    evidence = {}
    n_fraud_oof = 0
    if use_oof:
        honest_lo, honest_hi = oof_start, n_tr
        n_h = honest_hi - honest_lo
        e = np.linspace(honest_lo, honest_hi, 5).astype(int)
        for f in range(1, 4):
            cal_lo, cal_hi, ps_lo, ps_hi = int(e[0]), int(e[f]), int(e[f]), int(e[f + 1])
            y_cal, a_cal = ytr[cal_lo:cal_hi], atr[cal_lo:cal_hi]
            y_ps, a_ps = ytr[ps_lo:ps_hi], atr[ps_lo:ps_hi]
            if y_ps.sum() < 5 or len(y_ps) < 2000:
                continue
            n_fraud_oof += int(y_ps.sum())
            cap_cal = float(np.quantile(a_cal, 0.99))
            for sn in names:
                if sn not in oof_streams:
                    continue
                p_cal = oof_streams[sn][cal_lo:cal_hi]
                p_ps = oof_streams[sn][ps_lo:ps_hi]
                p_cal_c, p_ps_c = isotonic(p_cal, y_cal, p_ps)
                for ln in LAYER_NAMES:
                    fn = _fit_variant(ln, p_cal_c, y_cal, a_cal)
                    if fn is None:
                        continue
                    evidence[(sn, ln)] = evidence.get((sn, ln), []) + \
                        [nb_mean(fn(p_ps_c, a_ps), y_ps, a_ps, C_FP)]
                for ln in RAW_LAYERS:
                    fn = _fit_variant(ln, p_cal, y_cal, a_cal)
                    if fn is None:
                        continue
                    evidence[(sn, ln + "~raw")] = evidence.get((sn, ln + "~raw"), []) + \
                        [nb_mean(fn(p_ps, a_ps), y_ps, a_ps, C_FP)]
                a_cal_c = np.minimum(a_cal, cap_cal)
                for ln in LAYER_NAMES:
                    fn = _fit_variant(ln, p_cal_c, y_cal, a_cal_c)
                    if fn is None:
                        continue
                    evidence[(sn, ln + "~cap")] = evidence.get((sn, ln + "~cap"), []) + \
                        [nb_mean(fn(p_ps_c, a_ps), y_ps, a_ps, C_FP)]
    if not evidence:
        evidence = {("ens3", "bayes"): [0.0]}

    ev_pt = {k: float(np.mean(v)) for k, v in evidence.items()}

    val_pt = {}
    for (sn, ln) in ev_pt:
        if sn not in streams:
            continue
        p_raw_va = streams[sn][1]
        sc = _xval_score(p_raw_va, yva, ava, ln)
        if sc is not None:
            val_pt[(sn, ln)] = sc

    nf_o = max(n_fraud_oof, 1)
    nf_v = max(int(np.sum(yva)), 1)
    w_o, w_v = float(nf_o), float(nf_v)
    comb = {}
    for k in ev_pt:
        vo = ev_pt[k] * w_o
        vv = val_pt.get(k, 0.0) * w_v
        comb[k] = (vo + vv) / (w_o + w_v)
    ranked = sorted(comb.items(), key=lambda kv: -kv[1])[:TOPK]
    if os.environ.get("ACE_DEBUG"):
        print(f"[ace-debug] n_fraud_oof={nf_o} n_fraud_val={nf_v}", flush=True)
        for k, v in sorted(comb.items(), key=lambda kv: -kv[1])[:12]:
            print("[ace-debug] %-24s comb=%.6f oof=%.6f val=%.6f"
                  % ("/".join(k), v, ev_pt[k], val_pt.get(k, float("nan"))),
                  flush=True)
    ev = comb

    n_fraud_va = max(int(np.sum(yva)), 1)
    tie_eps = C_FP * np.sqrt(n_fraud_va) / max(n_va, 1)

    exhaust = []
    exhaust_rules = {}

    for sn in streams:
        _, p_va_x, p_te_x = streams[sn]
        try:
            p_va_xc, p_te_xc = isotonic(p_va_x, yva, p_te_x)
        except Exception as ex:
            if os.environ.get("ACE_DEBUG"):
                print(f"[exhaust] isotonic {sn} failed: {ex!r}", flush=True)
            continue
        for ln, fn_x in [(l, _fit_variant(l, p_va_xc, yva, ava)) for l in VARIANT_NAMES]:
            if fn_x is None:
                continue
            sc = _xval_score(p_va_x, yva, ava, ln)
            if sc is None:
                continue
            exhaust.append((sc, (sn, ln), fn_x, p_va_xc, p_te_xc))
            exhaust_rules[(sn, ln)] = (fn_x, p_va_xc, p_te_xc)
        for ln in RAW_LAYERS:
            fn_r = _fit_variant(ln, p_va_x, yva, ava)
            if fn_r is None:
                continue
            sc_r = _xval_score(p_va_x, yva, ava, ln + "~raw")
            if sc_r is None:
                continue
            key = (sn, ln + "~raw")
            exhaust.append((sc_r, key, fn_r, p_va_x, p_te_x))
            exhaust_rules[key] = (fn_r, p_va_x, p_te_x)
    try:
        sn_top = max(comb, key=lambda k: comb[k])[0]
        if sn_top in oof_streams and sn_top in streams:
            p_oof_top = oof_streams[sn_top]
            p_va_top, p_te_top = streams[sn_top][1], streams[sn_top][2]
            p_cal_va, p1_va = venn_abers(p_oof_top[oof_start:], ytr[oof_start:], p_va_top)
            _, p1_te = venn_abers(p_oof_top[oof_start:], ytr[oof_start:], p_te_top)
            p_va_xc, p_te_xc = isotonic(p1_va, yva, p1_te)
            for ln, fn_x in [(l, _fit_variant(l, p_va_xc, yva, ava)) for l in VARIANT_NAMES]:
                if fn_x is None:
                    continue
                sc = _xval_score(p1_va, yva, ava, ln)
                if sc is None:
                    continue
                exhaust.append((sc, (sn_top + "+va", ln), fn_x, p_va_xc, p_te_xc))
                exhaust_rules[(sn_top + "+va", ln)] = (fn_x, p_va_xc, p_te_xc)
    except Exception as ex:
        if os.environ.get("ACE_DEBUG"):
            print(f"[exhaust-va] failed: {ex!r}", flush=True)

    def _deploy_fn(sn, ln):
        if (sn, ln) in exhaust_rules:
            return exhaust_rules[(sn, ln)]
        if sn.endswith("+va"):
            return None
        if sn in streams:
            base_sn = sn.replace("+va", "")
            _, p_va, p_te = streams[base_sn]
            if ln.endswith("~raw"):
                fn = _fit_variant(ln[:-4], p_va, yva, ava)
                return None if fn is None else (fn, p_va, p_te)
            if ln.endswith("~cap"):
                p_va_c, p_te_c = isotonic(p_va, yva, p_te)
                cap_full = float(np.quantile(ava, 0.99))
                fn = _fit_variant(ln[:-4], p_va_c, yva, np.minimum(ava, cap_full))
                return None if fn is None else (fn, p_va_c, p_te_c)
            p_va_c, p_te_c = isotonic(p_va, yva, p_te)
            fn = _fit_variant(ln, p_va_c, yva, ava)
            return None if fn is None else (fn, p_va_c, p_te_c)
        return None

    evs = np.array([e for _, e in ranked], float)
    scale = max(np.mean(np.abs(evs)), 1e-9)
    wsoft = np.exp((evs - evs.max()) / scale)
    wsoft = wsoft / wsoft.sum()
    votes_va = np.zeros(len(yva))
    votes_te = np.zeros(len(yte))
    meta = []
    for (wi, ((sn, ln), e)) in zip(wsoft, ranked):
        got = _deploy_fn(sn, ln)
        if got is None:
            continue
        fn, p_va_c, p_te_c = got
        votes_va += wi * fn(p_va_c, ava)
        votes_te += wi * fn(p_te_c, ate)
        meta.append(dict(scorer=sn, layer=ln, ev=round(e, 6),
                         w=round(float(wi), 3)))

    best_val = None
    for (sn, ln), _ in ranked:
        got = _deploy_fn(sn, ln)
        if got is None:
            continue
        fn, p_va_c, p_te_c = got
        vnb = comb.get((sn, ln))
        if vnb is None:
            vnb = _xval_score(streams[sn.replace("+va", "")][1], yva, ava, ln)
        if vnb is None:
            continue
        if best_val is None or vnb > best_val[0]:
            best_val = (vnb, sn, ln, fn, p_va_c, p_te_c)
    if best_val is None:
        return np.zeros(len(yte), bool), np.zeros(len(yte)), \
            dict(rules=[], blend_cut=-2.0, val_nb=0.0)
    vnb, sn_b, ln_b, fn_b, pva_b, pte_b = best_val
    w_extra = float(wsoft.mean()) if len(wsoft) else 0.0
    votes_va = (1 - w_extra) * votes_va + w_extra * fn_b(pva_b, ava)
    votes_te = (1 - w_extra) * votes_te + w_extra * fn_b(pte_b, ate)
    meta.append(dict(scorer=sn_b, layer=ln_b, ev=round(vnb, 6),
                     w=round(w_extra, 3), member="anchor"))

    single_val = []
    for (sn, ln), _ in ranked:
        got = _deploy_fn(sn, ln)
        if got is None:
            continue
        fn, p_va_c, p_te_c = got
        sc = comb.get((sn, ln))
        if sc is None:
            continue
        single_val.append((sc, sn, ln, fn, p_va_c, p_te_c))
    if exhaust:
        ex_best = sorted(exhaust, key=lambda t: -t[0])[0]
        if ex_best[1] not in [(s, l) for (_, s, l, _, _, _) in single_val]:
            single_val.append((ex_best[0], ex_best[1][0], ex_best[1][1],
                               ex_best[2], ex_best[3], ex_best[4]))
    pos = votes_va[votes_va > 1e-9]
    if len(pos) >= 10:
        grid = np.unique(np.concatenate([
            np.quantile(pos, np.linspace(0.0, 1.0, 40)), [0.5]]))
        grid = grid[grid > 1e-9]
    else:
        grid = np.array([0.5])
    best_cut, best_vnb_pt = float(grid[0]), -np.inf
    for t in grid:
        nb_pt = nb_mean(votes_va >= t, yva, ava, C_FP)
        if nb_pt > best_vnb_pt:
            best_vnb_pt, best_cut = nb_pt, float(t)
    gaps = []
    for (_, s, l, fn, p_va_c, _p) in single_val:
        base_s = s.replace("+va", "")
        if "+va" in s or base_s not in streams or l not in VARIANT_NAMES:
            continue
        xf = _xval_score(streams[base_s][1], yva, ava, l)
        if xf is None:
            continue
        gaps.append(nb_mean(fn(p_va_c, ava), yva, ava, C_FP) - xf)
    opt_gap = float(np.mean(gaps)) if gaps else 0.0
    best_vnb_adj = best_vnb_pt - max(opt_gap, 0.0)
    best_single = max(single_val, key=lambda s: s[0]) if single_val else None
    noise_floor = C_FP * np.sqrt(n_fraud_va) / max(n_va, 1)
    use_blend = not (best_single is not None and
                     best_single[0] > best_vnb_adj + noise_floor)
    if not use_blend:
        _, sn, ln, fn, p_va_c, p_te_c = best_single
        alert_te = fn(p_te_c, ate)
        return alert_te, p_te_c, dict(
            rules=[dict(scorer=sn, layer=ln, ev=round(best_single[0], 6), w=1.0,
                        member="single_val_best")],
            blend_cut=-2.0, val_nb=round(best_single[0], 6))

    best_t = best_cut
    val_rate = float((votes_va >= best_t).mean())
    alert_rate_cap = max(3.0 * max(val_rate, 1e-4), 0.05)
    n_te = len(yte)
    warm = max(int(0.25 * n_te), 1)
    alert_te = np.zeros(n_te, bool)
    scores_te = votes_te.copy()
    switched_at = None
    top_rule = None
    if ranked:
        k0 = ranked[0][0]
        got = _deploy_fn(k0[0], k0[1])
        if got is not None:
            top_rule = got
    n_alert = 0
    for i in range(n_te):
        if i >= warm:
            run_rate = (n_alert / max(i, 1))
            if run_rate > alert_rate_cap and top_rule is not None and switched_at is None:
                switched_at = i
        if switched_at is not None:
            fn_sw, p_sw, _ = top_rule
            alert_te[i] = bool(fn_sw(p_sw[i:i + 1], ate[i:i + 1])[0])
            scores_te[i] = float(np.clip(p_sw[i], 0, 1))
        else:
            alert_te[i] = bool(votes_te[i] >= best_t)
            if alert_te[i]:
                n_alert += 1
    return alert_te, scores_te, dict(rules=meta, blend_cut=best_t,
                                      val_nb=round(best_vnb_pt, 6),
                                      drift_switched_at=switched_at)


# arm evaluation
def evaluate(score, y, amt, alert, t_op):
    return dict(nb=nb_of(alert, y, amt, C_FP),
                dr1=dr_at_fpr(score, y, amt, 0.01),
                f1=f1_of(alert, y),
                prauc=prauc(score, y),
                auc=auc(score, y),
                miss=miss_rate(alert, y, amt),
                alerts=float(alert.mean()))


# dataset runner
def run_dataset(ds, out_dir, n_origins=3, quick=False, origins_offset=0,
                origins_cap=0):
    t0 = time.time()
    df, feats = LOADERS[ds]()
    splits = make_splits(len(df), n_origins)
    raw_cols = [c for c in RAW_TEXT_COLS.get(ds, []) if c in df.columns]
    rows, tau_rows, budget_rows, select_rows = [], [], [], []
    print(f"[engine] {ENGINE_VERSION} | " + " | ".join(
        f"{fn} md5={hashlib.md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn), 'rb').read()).hexdigest()}"
        for fn in ("core.py", "run.py")), flush=True)
    print(f"[{ds}] {len(df)} rows, {len(feats)} feats, {len(splits)} origins "
          f"(raw-text cols encoded per split: {raw_cols})", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    _y = df["y"].values
    _win = []
    for _oi, (_tr, _va, _te) in enumerate(splits):
        _ytr = _y[_tr]
        _r = dict(ds=ds, origin=_oi, train_rows=len(_tr), train_frauds=int(_ytr.sum()),
                  val_rows=len(_va), val_frauds=int(_y[_va].sum()),
                  test_rows=len(_te), test_frauds=int(_y[_te].sum()))
        for _n in (120000, 150000, 200000, 250000):
            _r[f"recent{_n // 1000}k_frauds"] = int(_ytr[max(0, len(_ytr) - _n):].sum())
            _r[f"recent{_n // 1000}k_rows_used"] = len(recent_index(_ytr, _n))
        _win.append(_r)
    pd.DataFrame(_win).to_csv(os.path.join(out_dir, f"windows_{ds}.csv"), index=False)
    for _w in _win:
        print(f"[{ds}] origin {_w['origin']}: train {_w['train_rows']} rows / "
              f"{_w['train_frauds']} frauds, val {_w['val_rows']} / {_w['val_frauds']}, "
              f"test {_w['test_rows']} / {_w['test_frauds']}; recent-120k/150k/200k/250k "
              f"frauds {_w['recent120k_frauds']}/{_w['recent150k_frauds']}/"
              f"{_w['recent200k_frauds']}/{_w['recent250k_frauds']}", flush=True)

    for oi, (tr, va, te) in enumerate(splits):
        if oi < origins_offset:
            print(f"[{ds}] origin {oi} skipped (resume)", flush=True)
            continue
        if origins_cap and oi >= origins_cap:
            print(f"[{ds}] origin {oi} skipped (cap)", flush=True)
            continue
        Xtr = df.iloc[tr][feats + [c for c in raw_cols if c not in feats]]
        Xva = df.iloc[va][feats + [c for c in raw_cols if c not in feats]]
        Xte = df.iloc[te][feats + [c for c in raw_cols if c not in feats]]
        if raw_cols:
            Xtr, Xva, Xte = encode_split(Xtr, Xva, Xte, raw_cols)
        for _X in (Xtr, Xva, Xte):
            for _c in _X.columns:
                if _X[_c].dtype == "float64":
                    _X[_c] = _X[_c].astype("float32")
        ytr, yva, yte = df.iloc[tr]["y"].values, df.iloc[va]["y"].values, df.iloc[te]["y"].values
        ava, ate = df.iloc[va]["amt"].values, df.iloc[te]["amt"].values
        atr = df.iloc[tr]["amt"].values
        n_est = 120 if quick else 400
        spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)

        for seed in SEEDS:
            m_lgb = fit_lgbm(Xtr, ytr, seed, params=dict(n_estimators=n_est))
            m_w = fit_lgbm(Xtr, ytr, seed, weights=np.where(ytr == 1, spw, 1.0),
                           params=dict(n_estimators=n_est))
            m_xgb = fit_xgb(Xtr, ytr, seed)
            m_csx = fit_xgb(Xtr, ytr, seed, weights=np.where(ytr == 1, spw, 1.0))
            p1_va, p1_te = m_lgb.predict_proba(Xva)[:, 1], m_lgb.predict_proba(Xte)[:, 1]
            p2_va, p2_te = m_w.predict_proba(Xva)[:, 1], m_w.predict_proba(Xte)[:, 1]
            p3_va, p3_te = m_xgb.predict_proba(Xva)[:, 1], m_xgb.predict_proba(Xte)[:, 1]
            p4_va, p4_te = m_csx.predict_proba(Xva)[:, 1], m_csx.predict_proba(Xte)[:, 1]
            del m_lgb, m_w, m_xgb, m_csx
            gc.collect()
            streams = {
                "lgbm":   (None, p1_va, p1_te),
                "costwt": (None, p2_va, p2_te),
                "xgb":    (None, p3_va, p3_te),
                "csxgb":  (None, p4_va, p4_te),
                "ens3":   (None, (p1_va + p2_va + p3_va) / 3,
                           (p1_te + p2_te + p3_te) / 3),
                "ens2":   (None, (p1_va + p3_va) / 2,
                           (p1_te + p3_te) / 2),
                "ens4":   (None, (p1_va + p2_va + p3_va + p4_va) / 4,
                           (p1_te + p2_te + p3_te + p4_te) / 4),
            }
            try:
                sub = _recent(ytr, 150000, "stack")
                members = fit_soft_vote(Xtr.iloc[sub], ytr[sub], seed)
                p5_va = soft_vote_proba(members, Xva)
                p5_te = soft_vote_proba(members, Xte)
                del members
                streams["stack"] = (None, p5_va, p5_te)
                stack_te = p5_te
                stack_va = p5_va
            except Exception as e:
                print("stack stream unavailable:", e, flush=True)
                stack_te = stack_va = None

            try:
                thr90 = np.quantile(atr, 0.9)
                hi_tr = atr >= thr90
                p6_va, p6_te = p1_va.copy(), p1_te.copy()
                if hi_tr.sum() > 500 and ytr[hi_tr].sum() >= 5:
                    m_hi = fit_lgbm(Xtr[hi_tr], ytr[hi_tr], seed,
                                    params=dict(n_estimators=150))
                    hi_va = ava >= thr90
                    hi_te = ate >= thr90
                    p6_va[hi_va] = 0.5 * p1_va[hi_va] + 0.5 * m_hi.predict_proba(Xva[hi_va])[:, 1]
                    p6_te[hi_te] = 0.5 * p1_te[hi_te] + 0.5 * m_hi.predict_proba(Xte[hi_te])[:, 1]
                    del m_hi
                streams["twostage"] = (None, p6_va, p6_te)
            except Exception as e:
                print("twostage stream unavailable:", e, flush=True)

            oof_neutral = False
            try:
                oof, oof_start = make_oof(Xtr, ytr, seed,
                                          max(120, n_est // 2))
            except Exception as e:
                print("oof unavailable:", e, flush=True)
                oof, oof_start = None, 0
            if oof is None:
                print("oof unavailable: using neutral default rule", flush=True)
                oof = {"ens3": np.zeros(len(ytr))}
                oof_start = len(ytr) - 1
                oof_neutral = True
            alert, scores_te, meta = ace_v2_full(streams, ytr, atr, yva, ava,
                                                 yte, ate, oof_streams=oof,
                                                 oof_start=oof_start)
            r = evaluate(scores_te, yte, ate, alert, 0.5)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="ACE", **r))
            _sn0 = (meta["rules"][0]["scorer"] if meta["rules"] else "lgbm") \
                .replace("+va", "")
            _ln0 = (meta["rules"][0]["layer"] if meta["rules"] else "bayes") \
                .replace("~raw", "").replace("~cap", "")
            for m_ in meta["rules"]:
                select_rows.append(dict(ds=ds, origin=oi, seed=seed,
                                        scorer=m_["scorer"], layer=m_["layer"],
                                        ev=m_["ev"], blend_cut=meta["blend_cut"],
                                        val_nb=meta["val_nb"]))

            p0_va_c, p0_te_c = isotonic(p1_va, yva, p1_te)
            t_star = global_tau_star(p0_va_c, yva, ava, C_FP)
            r = evaluate(p0_te_c, yte, ate, p0_te_c >= t_star, t_star)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B1_plain", **r))
            r = evaluate(p0_te_c, yte, ate, bayes_rule(p0_te_c, ate), 0.5)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="CBDS", **r))
            budget_rows.append(dict(
                ds=ds, origin=oi, seed=seed,
                tau_star=t_star, miss_star=miss_rate(p0_te_c >= t_star, yte, ate),
                miss_ace=miss_rate(alert, yte, ate),
                tau_vcrc=vcrc_threshold(p0_va_c, yva, ava, C_FP, BUDGET)))

            try:
                if oof_neutral:
                    raise KeyError("no honest OOF: probe not runnable")
                cands = [s for s in (_sn0, "lgbm") if s in oof]
                if not cands:
                    raise KeyError(f"no honest OOF stream for {_sn0}")
                best_sn = cands[0]
                p_oof_sn = oof[best_sn]
                p_raw_i2 = p1_va if best_sn == "lgbm" else streams[best_sn][1]
                _, p1_va_i2 = venn_abers(p_oof_sn[oof_start:], ytr[oof_start:], p_raw_i2)
                _, p1_te_i2 = venn_abers(p_oof_sn[oof_start:], ytr[oof_start:], streams[best_sn][2])
                p_va2_c, p_te2_c = isotonic(p1_va_i2, yva, p1_te_i2)
                fn2 = _fit_variant(_ln0, p_va2_c, yva, ava)
                r = evaluate(p_te2_c, yte, ate, fn2(p_te2_c, ate), 0.5)
            except Exception as e:
                print("I2 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I2_vennabers", **r))

            _, p_e_va, p_e_te = streams["ens3"]
            pe_va_c, pe_te_c = isotonic(p_e_va, yva, p_e_te)
            r = evaluate(pe_te_c, yte, ate, bayes_rule(pe_te_c, ate), 0.5)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I3_ens3", **r))

            try:
                sn4, ln4 = _sn0, _ln0
                _, p_va4, p_te4 = streams[sn4]
                hv = len(yva) // 2
                p_va4c, p_te4c = isotonic(p_va4[hv:], yva[hv:], p_te4)
                fn4 = _fit_variant(ln4, p_va4c, yva[hv:], ava[hv:])
                r = evaluate(p_te4c, yte, ate, fn4(p_te4c, ate), 0.5)
            except Exception as e:
                print("I4 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I4_driftrefit", **r))

            t_v = vcrc_threshold(p0_va_c, yva, ava, C_FP, BUDGET)
            r = evaluate(p0_te_c, yte, ate, alert | (p0_te_c >= t_v), t_v)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I5_vcrc_guard", **r))

            try:
                cap_tr = float(np.quantile(atr, 0.99))
                sn6, ln6 = _sn0, _ln0
                _, p_va6, p_te6 = streams[sn6]
                p_va6c, p_te6c = isotonic(p_va6, yva, p_te6)
                fn6 = _fit_variant(ln6, p_va6c, yva, np.minimum(ava, cap_tr))
                r = evaluate(p_te6c, yte, ate, fn6(p_te6c, ate), 0.5)
            except Exception as e:
                print("I6 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I6_capamt", **r))

            try:
                sn7 = _sn0
                _, p_va7, p_te7 = streams[sn7]
                p_va7c, p_te7c = isotonic(p_va7, yva, p_te7)
                ta_m = TauA(n_bands=10, min_frauds=30, c_fp=C_FP, monotone=True)
                fn7 = ta_m.fit(p_va7c, yva, ava).decide
                r = evaluate(p_te7c, yte, ate, fn7(p_te7c, ate), 0.5)
            except Exception as e:
                print("I7 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I7_monotone", **r))

            try:
                sn8 = _sn0
                _, p_va8, p_te8 = streams[sn8]
                p_va8c, p_te8c = isotonic(p_va8, yva, p_te8)
                ta_f = TauA(n_bands=20, min_frauds=20, c_fp=C_FP)
                fn8 = ta_f.fit(p_va8c, yva, ava).decide
                for (bl, bh), tt in zip(ta_f.edges_, ta_f.taus_):
                    tau_rows.append(dict(ds=ds, origin=oi, seed=seed, stream=sn8,
                                         layer="taua20", band_lo=float(bl),
                                         band_hi=float(bh), tau=float(tt)))
                r = evaluate(p_te8c, yte, ate, fn8(p_te8c, ate), 0.5)
            except Exception as e:
                print("I8 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I8_octiles", **r))

            _, p9_va, p9_te = streams["costwt"]
            p9v_c, p9t_c = isotonic(p9_va, yva, p9_te)
            r = evaluate(p9t_c, yte, ate, bayes_rule(p9t_c, ate), 0.5)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I9_costwt", **r))

            try:
                _, p10_va, p10_te = streams["twostage"]
                p10v_c, p10t_c = isotonic(p10_va, yva, p10_te)
                fn10 = _fit_variant(_ln0, p10v_c, yva, ava)
                r = evaluate(p10t_c, yte, ate, fn10(p10t_c, ate), 0.5)
            except Exception as e:
                print("I10 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="I10_twostage", **r))

            pv_b, pt_b = p4_va, p4_te
            grid = np.unique(np.quantile(pv_b, np.linspace(0.05, 0.995, 200)))
            from sklearn.metrics import f1_score as _f1s
            f1s = [_f1s(yva, (pv_b >= t).astype(int), zero_division=0) for t in grid]
            t_f1 = float(grid[int(np.argmax(f1s))])
            r = evaluate(pt_b, yte, ate, pt_b >= t_f1, t_f1)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B01_sang_csxgb_f1", **r))

            t_fo = global_tau_star(pv_b, yva, ava, C_FP)
            r = evaluate(pt_b, yte, ate, pt_b >= t_fo, t_fo)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B02_flxgb", **r))

            b03_ok = False
            try:
                from imblearn.over_sampling import SMOTE
                sm = SMOTE(random_state=seed)
                if len(ytr) > 120000:
                    sub = _recent(ytr, 120000, "B03")
                    Xr, yr = sm.fit_resample(Xtr.iloc[sub], ytr[sub])
                else:
                    Xr, yr = sm.fit_resample(Xtr, ytr)
                senet = fit_senet_bilstm(Xr, yr, Xva, seed=seed)
                if senet is not None:
                    _, _, predict_se = senet
                    pv_se = predict_se(Xva)
                    pt_se = predict_se(Xte)
                    grid_s = np.unique(np.quantile(pv_se, np.linspace(0.05, 0.995, 200)))
                    f1s_s = [_f1s(yva, (pv_se >= t).astype(int), zero_division=0) for t in grid_s]
                    t_se = float(grid_s[int(np.argmax(f1s_s))])
                    r = evaluate(pt_se, yte, ate, pt_se >= t_se, t_se)
                    b03_ok = True
                else:
                    print("B03 skip: torch unavailable — arm omitted this cell",
                          flush=True)
            except Exception as e:
                print("B03 fail", e, flush=True)
            if not b03_ok:
                rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B03_senet",
                                 nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                                 auc=np.nan, miss=np.nan, alerts=np.nan))
            else:
                rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B03_senet", **r))

            if not quick:
                try:
                    from imblearn.over_sampling import SMOTE
                    sm = SMOTE(random_state=seed)
                    if len(ytr) > 200000:
                        sub = _recent(ytr, 200000, "B04")
                        Xr, yr = sm.fit_resample(Xtr.iloc[sub], ytr[sub])
                    else:
                        Xr, yr = sm.fit_resample(Xtr, ytr)
                    m_sl = fit_lgbm(Xr, yr, seed, params=dict(n_estimators=300))
                    pv_l = m_sl.predict_proba(Xva)[:, 1]
                    pt_l = m_sl.predict_proba(Xte)[:, 1]
                    pv_l_c, pt_l_c = isotonic(pv_l, yva, pt_l)
                    t_l = global_tau_star(pv_l_c, yva, ava, C_FP)
                    r = evaluate(pt_l_c, yte, ate, pt_l_c >= t_l, t_l)
                except Exception as e:
                    print("B04 fail", e, flush=True)
                    r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                             auc=np.nan, miss=np.nan, alerts=np.nan)
                rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B04_smote_lgbm", **r))

                try:
                    from sklearn.ensemble import RandomForestClassifier, StackingClassifier
                    from sklearn.linear_model import LogisticRegression
                    sub = _recent(ytr, 150000, "B06")
                    st = StackingClassifier(
                        estimators=[("rf", RandomForestClassifier(n_estimators=80, n_jobs=4,
                                                                 random_state=seed)),
                                    ("xgb", new_xgb(seed))],
                        final_estimator=LogisticRegression(max_iter=200), cv=2, n_jobs=4)
                    st.fit(Xtr.iloc[sub], ytr[sub])
                    pv_st, pt_st = st.predict_proba(Xva)[:, 1], st.predict_proba(Xte)[:, 1]
                    t_st = global_tau_star(pv_st, yva, ava, C_FP)
                    r = evaluate(pt_st, yte, ate, pt_st >= t_st, t_st)
                except Exception as e:
                    print("B06 fail", e, flush=True)
                    r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                             auc=np.nan, miss=np.nan, alerts=np.nan)
                rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B06_stacking", **r))

                try:
                    if stack_va is None or stack_te is None:
                        raise RuntimeError("stack stream unavailable in this cell")
                    t_v2 = global_tau_star(stack_va, yva, ava, C_FP)
                    r = evaluate(stack_te, yte, ate, stack_te >= t_v2, t_v2)
                except Exception as e:
                    print("B07 fail", e, flush=True)
                    r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                             auc=np.nan, miss=np.nan, alerts=np.nan)
                rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B07_softvote", **r))

            _, p5c_va, p5c_te = streams["costwt"]
            p5v_c, p5t_c = isotonic(p5c_va, yva, p5c_te)
            t_c = global_tau_star(p5v_c, yva, ava, C_FP)
            r = evaluate(p5t_c, yte, ate, p5t_c >= t_c, t_c)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B05_cslgbm_nb", **r))

            rng = np.random.default_rng(seed)
            best_h = None
            for draw in range(8 if quick else 20):
                params = dict(num_leaves=int(rng.choice([31, 63, 127])),
                              learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                              min_child_samples=int(rng.choice([20, 50, 100])),
                              n_estimators=max(80, n_est // 2))
                m_h = fit_lgbm(Xtr, ytr, seed, params=params)
                pv_h = m_h.predict_proba(Xva)[:, 1]
                pt_h = m_h.predict_proba(Xte)[:, 1]
                pv_h_c, pt_h_c = isotonic(pv_h, yva, pt_h)
                t_h = global_tau_star(pv_h_c, yva, ava, C_FP)
                vnb_h = nb_of(pv_h_c >= t_h, yva, ava, C_FP)
                if best_h is None or vnb_h > best_h[0]:
                    best_h = (vnb_h, pt_h_c, t_h)
            _, pt_h, t_h = best_h
            r = evaluate(pt_h, yte, ate, pt_h >= t_h, t_h)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B08_hpo_lgbm", **r))

            try:
                key = "card1" if ds == "ieee" else ("cc_num" if ds == "sparkov" else "amt_decile")
                df_tr, df_va, df_te = df.iloc[tr], df.iloc[va], df.iloc[te]

                def entity_key(d):
                    if key == "amt_decile":
                        edges = np.quantile(d["amt"].values, np.linspace(0, 1, 11))
                        return np.clip(np.searchsorted(edges, d["amt"].values, side="right") - 1, 0, 9)
                    return d[key].values

                def nb_feats(d_cur, key_cur, ref, ref_key):
                    out = pd.DataFrame(index=np.arange(len(d_cur)))
                    if len(ref) == 0:
                        out["nb_rate"] = 0.0
                        out["nb_cnt"] = 0.0
                        return out
                    rdf = pd.DataFrame({"k": np.asarray(ref_key), "y": np.asarray(ref["y"].values)})
                    g = rdf.groupby("k")["y"].mean()
                    s = rdf.groupby("k").size()
                    out["nb_rate"] = pd.Series(np.asarray(key_cur)).map(g).fillna(0).values
                    out["nb_cnt"] = pd.Series(np.asarray(key_cur)).map(s).fillna(0).values
                    return out

                n_tr2 = len(df_tr)
                oof_e = []
                n_folds = 5
                fold_edges = np.linspace(0, n_tr2, n_folds + 1).astype(int)
                k_tr = entity_key(df_tr)
                for fi in range(n_folds):
                    lo_i, hi_i = fold_edges[fi], fold_edges[fi + 1]
                    past = df_tr.iloc[:lo_i]
                    if len(past) == 0:
                        enc = pd.DataFrame({"nb_rate": np.zeros(hi_i - lo_i),
                                            "nb_cnt": np.zeros(hi_i - lo_i)})
                    else:
                        k_past = entity_key(past)
                        enc = nb_feats(df_tr.iloc[lo_i:hi_i], k_tr[lo_i:hi_i], past, k_past)
                    oof_e.append(enc)
                tr_nb = pd.concat(oof_e).reset_index(drop=True)
                Xtr_n = pd.concat([Xtr.reset_index(drop=True), tr_nb], axis=1)
                va_nb = nb_feats(df_va, entity_key(df_va), df_tr, k_tr)
                Xva_n = pd.concat([Xva.reset_index(drop=True), va_nb], axis=1)
                k_trva = np.concatenate([k_tr, entity_key(df_va)])
                te_nb = nb_feats(df_te, entity_key(df_te),
                                 pd.concat([df_tr, df_va]), k_trva)
                Xte_n = pd.concat([Xte.reset_index(drop=True), te_nb], axis=1)
                m_n = fit_lgbm(Xtr_n, ytr, seed, params=dict(n_estimators=n_est))
                pv_n = m_n.predict_proba(Xva_n)[:, 1]
                pt_n = m_n.predict_proba(Xte_n)[:, 1]
                pv_n_c, pt_n_c = isotonic(pv_n, yva, pt_n)
                t_n = global_tau_star(pv_n_c, yva, ava, C_FP)
                r = evaluate(pt_n_c, yte, ate, pt_n_c >= t_n, t_n)
            except Exception as e:
                print("B09 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B09_graphfeat", **r))

            try:
                mu = atr[ytr == 1].mean() if (ytr == 1).any() else atr.mean()
                kappa = C_FP / max(mu, 1e-9)
                cap99_tr = np.quantile(atr, 0.99)
                w_b = np.clip(np.where(
                    ytr == 1,
                    1.0 + kappa * np.minimum(atr, cap99_tr) / max(mu, 1e-9), 1.0), 1, 50)
                m_b = fit_lgbm(Xtr, ytr, seed, weights=w_b, params=dict(n_estimators=n_est))
                pv_b10 = m_b.predict_proba(Xva)[:, 1]
                pt_b10 = m_b.predict_proba(Xte)[:, 1]
                pv_b10_c, pt_b10_c = isotonic(pv_b10, yva, pt_b10)
                t_b10 = global_tau_star(pv_b10_c, yva, ava, C_FP)
                r = evaluate(pt_b10_c, yte, ate, pt_b10_c >= t_b10, t_b10)
            except Exception as e:
                print("B10 fail", e, flush=True)
                r = dict(nb=np.nan, dr1=np.nan, f1=np.nan, prauc=np.nan,
                         auc=np.nan, miss=np.nan, alerts=np.nan)
            rows.append(dict(ds=ds, origin=oi, seed=seed, arm="B10_amtweight", **r))

            print(f"[{ds}] origin {oi} seed {seed} done ({time.time()-t0:.0f}s) "
                  + (f"top={meta['rules'][0]['scorer']}/{meta['rules'][0]['layer']} "
                     f"blend_cut={meta['blend_cut']:.2f}" if meta.get("rules") else "(no rule)"),
                  flush=True)

    os.makedirs(out_dir, exist_ok=True)
    cells = pd.DataFrame(rows)
    cells.to_csv(f"{out_dir}/cells_{ds}.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(f"{out_dir}/tau_curves_{ds}.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(f"{out_dir}/budget_{ds}.csv", index=False)
    sel_df = pd.DataFrame(select_rows)
    sel_df.to_csv(f"{out_dir}/selection_{ds}.csv", index=False)

    hl = cells.groupby("arm")[["nb", "dr1", "f1", "prauc", "auc", "miss", "alerts"]].mean()
    hl.to_csv(f"{out_dir}/headline_{ds}.csv")
    print(f"[{ds}] DONE in {time.time()-t0:.0f}s — {len(cells)} rows", flush=True)
    print(hl.round(3).to_string(), flush=True)
    return cells


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["ulb", "ieee", "sparkov", "paysim", "banksim", "ctmf"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--origins", type=int, default=3)
    ap.add_argument("--origins-offset", type=int, default=0,
                    help="skip the first k origins (resume mode)")
    ap.add_argument("--origins-cap", type=int, default=0,
                    help="stop before this origin index (0 = no cap)")
    a = ap.parse_args()
    run_dataset(a.dataset, a.out, n_origins=a.origins, quick=a.quick,
                origins_offset=a.origins_offset, origins_cap=a.origins_cap)
