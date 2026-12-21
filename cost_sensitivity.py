import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

import core
import run as ace_run


# tiered benefit
def tiered_net_benefit(alerts, y, amt, c0=5.0, alpha=0.0):
    alerts = np.asarray(alerts, dtype=bool)
    y = np.asarray(y, dtype=np.int64)
    amt = np.asarray(amt, dtype=np.float64)
    c_vec = c0 + alpha * np.maximum(amt, 0.0)
    return float(np.sum(amt[alerts & (y == 1)]) - np.sum(c_vec[alerts & (y == 0)]))


# evaluate cost
def evaluate_cost_point(Xtr, ytr, atr, Xva, yva, ava, Xte, yte, ate, c_fp, seed=2026, alpha=0.0):
    old_c = ace_run.C_FP
    ace_run.C_FP = float(c_fp)
    try:
        m = core.fit_lgbm(Xtr, ytr, seed=seed)
        p_va = m.predict_proba(Xva)[:, 1]
        p_te = m.predict_proba(Xte)[:, 1]

        p_va_cal, p_te_cal = core.isotonic(p_va, yva, p_te)
        p_va_cal = np.clip(p_va_cal, 0.001, 0.999)
        p_te_cal = np.clip(p_te_cal, 0.001, 0.999)

        tau_star = core.global_tau_star(p_va_cal, yva, ava, c_fp=c_fp)
        a_b1 = p_te_cal >= tau_star

        a_cbds = core.bayes_rule(p_te_cal, ate, c_fp=c_fp)

        fn_taua = ace_run.fit_layer("taua", p_va_cal, yva, ava)
        a_taua = fn_taua(p_te_cal, ate)

        a_all = np.ones_like(yte, dtype=bool)

        return {
            "c_fp": float(c_fp),
            "alpha": float(alpha),
            "nb_alert_all": tiered_net_benefit(a_all, yte, ate, c0=c_fp, alpha=alpha),
            "nb_B1_global": tiered_net_benefit(a_b1, yte, ate, c0=c_fp, alpha=alpha),
            "nb_CBDS_bayes": tiered_net_benefit(a_cbds, yte, ate, c0=c_fp, alpha=alpha),
            "nb_ACE_tau_a": tiered_net_benefit(a_taua, yte, ate, c0=c_fp, alpha=alpha),
            "alert_rate_B1": float(np.mean(a_b1)),
            "alert_rate_CBDS": float(np.mean(a_cbds)),
            "alert_rate_tau_a": float(np.mean(a_taua)),
        }
    finally:
        ace_run.C_FP = old_c


# smoke test
def run_smoke_test():
    rng = np.random.default_rng(2026)
    n = 6000
    X = rng.normal(size=(n, 8)).astype(np.float32)
    amt = np.exp(rng.normal(loc=4.0, scale=1.6, size=n))
    logits = -4.2 + 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.35 * np.log1p(amt)
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype(np.int64)

    Xtr, ytr, atr = X[:3000], y[:3000], amt[:3000]
    Xva, yva, ava = X[3000:4500], y[3000:4500], amt[3000:4500]
    Xte, yte, ate = X[4500:], y[4500:], amt[4500:]

    rows = []
    for c in [1.0, 5.0, 25.0, 100.0]:
        rows.append(evaluate_cost_point(Xtr, ytr, atr, Xva, yva, ava, Xte, yte, ate, c_fp=c))
    df = pd.DataFrame(rows)
    print("Smoke test passed! Synthetic cost-sensitivity summary:")
    print(df.to_string(index=False))


# cli entry
def main():
    parser = argparse.ArgumentParser(description="ACE Cost-Sensitivity Analysis")
    parser.add_argument("--dataset", choices=list(core.LOADERS.keys()), default="paysim")
    parser.add_argument("--c_fp_list", nargs="+", type=float, default=[5.0, 500.0, 5000.0, 50000.0])
    parser.add_argument("--alpha", type=float, default=0.0, help="Optional proportional cost slope in c_FP(a) = c0 + alpha*a")
    parser.add_argument("--origin", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data_root", type=str, default="/kaggle/input")
    parser.add_argument("--out_dir", type=str, default="cost_sensitivity_out")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    df, feats = core.LOADERS[args.dataset](root=args.data_root)
    X = df[feats]
    y = df["y"].values
    amt = df["amt"].values
    cat_cols = [c for c in core.RAW_TEXT_COLS.get(args.dataset, []) if c in feats]
    splits = core.make_splits(len(y), n_origins=3)
    tr_idx, va_idx, te_idx = splits[args.origin]

    Xtr, Xva, Xte = core.encode_split(X.iloc[tr_idx].copy(), X.iloc[va_idx].copy(), X.iloc[te_idx].copy(), cat_cols)
    ytr, yva, yte = y[tr_idx], y[va_idx], y[te_idx]
    atr, ava, ate = amt[tr_idx], amt[va_idx], amt[te_idx]

    rows = []
    for c_fp in args.c_fp_list:
        res = evaluate_cost_point(Xtr, ytr, atr, Xva, yva, ava, Xte, yte, ate, c_fp=c_fp, seed=args.seed, alpha=args.alpha)
        res["dataset"] = args.dataset
        res["origin"] = args.origin
        res["seed"] = args.seed
        rows.append(res)
        print(json.dumps(res))

    out_csv = os.path.join(args.out_dir, f"cost_sensitivity_{args.dataset}_orig{args.origin}_seed{args.seed}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved cost-sensitivity results to {out_csv}")


if __name__ == "__main__":
    main()
