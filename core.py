import numpy as np
import pandas as pd


# load datasets
def load_ulb(root="/kaggle/input"):
    import glob
    hits = glob.glob(f"{root}/**/creditcard.csv", recursive=True)
    if not hits:
        hits = glob.glob(r"C:\Users\Javad\my-project\data\**\creditcard.csv", recursive=True)
    df = pd.read_csv(hits[0])
    df = df.rename(columns={"Class": "y", "Amount": "amt"})
    df["t"] = df["Time"].values
    df = df.sort_values("t").reset_index(drop=True)
    feats = [c for c in df.columns if c.startswith("V")]
    return df[feats + ["amt", "t", "y"]].copy(), feats


def load_ieee(root="/kaggle/input"):
    import glob
    trx_hits = glob.glob(f"{root}/**/train_transaction.csv", recursive=True)
    id_hits = glob.glob(f"{root}/**/train_identity.csv", recursive=True)
    TRX_DTYPES = {"TransactionID": "int64", "isFraud": "int8",
                  "TransactionDT": "int64", "TransactionAmt": "float32"}
    trx = pd.read_csv(trx_hits[0], dtype=TRX_DTYPES)
    for c in trx.columns:
        if c not in TRX_DTYPES and trx[c].dtype == "float64":
            trx[c] = trx[c].astype("float32")
    try:
        idf = pd.read_csv(id_hits[0], dtype={"TransactionID": "int64"})
        for c in idf.columns:
            if c != "TransactionID" and idf[c].dtype == "float64":
                idf[c] = idf[c].astype("float32")
        df = trx.merge(idf, on="TransactionID", how="left")
    except Exception:
        df = trx.copy()
    del trx, idf
    df["y"] = df["isFraud"].values.astype("int8")
    df["amt"] = df["TransactionAmt"].values.astype("float64")
    df["t"] = df["TransactionDT"].values.astype("int64")
    df = df.sort_values("t").reset_index(drop=True)
    drop = {"isFraud", "TransactionID", "TransactionDT", "TransactionAmt"}
    feats = [c for c in df.columns if c not in drop and df[c].dtype != object and c not in ("amt", "t", "y")]
    df[feats] = df[feats].fillna(-999.0).astype("float32")
    return df[feats + ["amt", "t", "y"]].copy(), feats


def load_sparkov(root="/kaggle/input"):
    import glob
    tr_hits = glob.glob(f"{root}/**/fraudTrain.csv", recursive=True)
    te_hits = glob.glob(f"{root}/**/fraudTest.csv", recursive=True)
    if not tr_hits:
        raise FileNotFoundError("sparkov: fraudTrain.csv not found")
    if not te_hits:
        raise FileNotFoundError("sparkov: fraudTest.csv not found — refusing to "
                                "duplicate the train file as test")
    tr = pd.read_csv(tr_hits[0])
    te = pd.read_csv(te_hits[0])
    seen = set(tr["trans_num"])
    dup = te["trans_num"].isin(seen)
    if dup.any():
        te = te.loc[~dup].reset_index(drop=True)
        print(f"[sparkov] dropped {int(dup.sum())} trans_num duplicates vs train", flush=True)
    df = pd.concat([tr, te], ignore_index=True)
    df["y"] = df["is_fraud"].values
    df["amt"] = df["amt"].values
    df["t"] = pd.to_datetime(df["trans_date_trans_time"]).values.astype("int64") // 10**9
    df = df.sort_values("t").reset_index(drop=True)
    if df["trans_num"].duplicated().any():
        df = df.drop_duplicates(subset="trans_num").reset_index(drop=True)
    raw_cols = ["category", "gender", "state", "job", "merchant", "city"]
    keep = [c for c in raw_cols if c in df.columns]
    drop = {"is_fraud", "trans_date_trans_time", "first", "last", "street", "city",
            "state", "zip", "job", "dob", "trans_num", "merchant", "category",
            "gender", "unix_time", "Unnamed: 0"} | set(keep)
    df["amt_log"] = np.log1p(df["amt"].values)
    feats = [c for c in df.columns if c not in drop and c not in {"t", "y", "amt"}
             and (df[c].dtype != object)] + keep
    return df[feats + ["amt", "t", "y"]].copy(), feats


def load_paysim(root="/kaggle/input"):
    import glob
    hits = glob.glob(f"{root}/**/PS_20174392719_1491204439457_log.csv", recursive=True) \
        or glob.glob(f"{root}/**/PS_log.csv", recursive=True)
    if not hits:
        hits = glob.glob(r"C:\Users\Javad\my-project\data\paysim\**\*.csv", recursive=True)
    use = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "isFraud"]
    df = pd.read_csv(hits[0], usecols=use)
    df["y"] = df["isFraud"].values.astype("int8")
    df["amt"] = df["amount"].values.astype("float64")
    df["t"] = df["step"].values.astype("int64")
    df["t"] = df["t"] * 3600 + np.arange(len(df))
    df["amt_log"] = np.log1p(df["amt"].values)
    df["hour"] = (df["step"].values.astype("int64") % 24).astype("float32")
    feats = ["amt_log", "oldbalanceOrg", "oldbalanceDest", "hour"]
    out = df[feats + ["type", "amt", "t", "y"]].copy()
    return out, feats


def load_banksim(root="/kaggle/input"):
    import glob
    hits = glob.glob(f"{root}/**/bs140513_032310.csv", recursive=True)
    if not hits:
        hits = glob.glob(r"C:\Users\Javad\my-project\data\banksim\**\*.csv", recursive=True)
    use = ["step", "age", "gender", "zipcodeOri", "category", "amount", "fraud"]
    df = pd.read_csv(hits[0], usecols=use)
    df["y"] = df["fraud"].values.astype("int8")
    df["amt"] = df["amount"].values.astype("float64")
    df["t"] = df["step"].values.astype("int64")
    df["t"] = df["t"] * 86400 + np.arange(len(df))
    df["amt_log"] = np.log1p(df["amt"].values)
    df["age_code"] = df["age"].astype("category").cat.codes.astype("int32")
    feats = ["age_code", "amt_log"]
    out = df[feats + ["gender", "zipcodeOri", "category", "amt", "t", "y"]].copy()
    return out, feats


def load_ctmf(root="/kaggle/input"):
    import glob, json
    hits = glob.glob(f"{root}/**/transactions_data.csv", recursive=True)
    if not hits:
        hits = glob.glob(r"C:\Users\Javad\my-project\data\ctmf\**\transactions_data.csv",
                         recursive=True)
    lab_hits = glob.glob(f"{root}/**/train_fraud_labels.json", recursive=True) \
        or glob.glob(r"C:\Users\Javad\my-project\data\ctmf\**\train_fraud_labels.json",
                     recursive=True)
    lab = json.load(open(lab_hits[0]))["target"]
    ser = pd.Series(np.array([1 if v == "Yes" else 0 for v in lab.values()],
                              dtype="int8"),
                     index=np.array([int(k) for k in lab.keys()], dtype="int64"))
    del lab
    usecols = ["id", "date", "amount", "use_chip", "merchant_city",
               "merchant_state", "mcc", "errors"]
    df = pd.read_csv(hits[0], usecols=usecols,
                     dtype={"mcc": "int32",
                            "use_chip": "category",
                            "merchant_city": "category",
                            "merchant_state": "category",
                            "errors": "category"})
    y = df["id"].map(ser).fillna(0).values.astype("int8")
    keep = df["id"].isin(ser.index).values
    del ser
    df = df.loc[keep].reset_index(drop=True)
    y = y[keep]
    df["amt"] = (df["amount"].str.replace("$", "", regex=False)
                 .str.replace(",", "").astype("float32"))
    tvals = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S").values.astype("int64") // 10**9
    order = np.argsort(tvals, kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    y = y[order]
    df["t"] = tvals[order]
    df["mcc_code"] = df["mcc"].astype("int32")
    df["amt_log"] = np.log1p(df["amt"].clip(lower=0).values).astype("float32")
    raw_cols = ["use_chip", "merchant_city", "merchant_state", "errors"]
    feats = ["mcc_code", "amt_log"] + raw_cols
    df["y"] = y
    out = df[feats + ["amt", "t", "y"]].copy()
    return out, feats


LOADERS = {"ulb": load_ulb, "ieee": load_ieee, "sparkov": load_sparkov,
           "paysim": load_paysim, "banksim": load_banksim, "ctmf": load_ctmf}

RAW_TEXT_COLS = {"sparkov": ["category", "gender", "state", "job", "merchant", "city"],
                 "paysim": ["type"],
                 "banksim": ["gender", "zipcodeOri", "category"],
                 "ctmf": ["use_chip", "merchant_city", "merchant_state", "errors"]}


# split encoding
def encode_split(Xtr, Xva, Xte, cols):
    for c in cols:
        uniques = pd.unique(Xtr[c])
        vocab = pd.Series(range(len(uniques)), index=pd.Index(uniques))
        Xtr = Xtr.copy(); Xva = Xva.copy(); Xte = Xte.copy()
        for X in (Xtr, Xva, Xte):
            m = X[c].map(vocab)
            code = np.asarray(m, dtype="float64")
            X[c] = np.where(np.isnan(code), -1, code).astype("int32")
    return Xtr, Xva, Xte


# rolling splits
def make_splits(n, n_origins=3, val_frac=0.10, test_frac=0.20):
    splits = []
    test_size = int(n * test_frac)
    val_size = int(n * val_frac)
    block = test_size
    top = n
    for k in range(n_origins):
        te_hi = top - k * block
        te_lo = te_hi - block
        va_hi = te_lo
        va_lo = va_hi - val_size
        if te_lo <= int(n * 0.20):
            continue
        tr_idx = np.arange(0, va_lo)
        va_idx = np.arange(va_lo, va_hi)
        te_idx = np.arange(te_lo, te_hi)
        assert int(tr_idx[-1]) < int(va_idx[0]) <= int(va_idx[-1]) < int(te_idx[0])
        if len(tr_idx) > 0 and len(va_idx) > 500 and len(te_idx) > 1000:
            splits.append((tr_idx, va_idx, te_idx))
    splits = splits[::-1]
    tes = [s[2] for s in splits]
    for i in range(len(tes)):
        for j in range(i + 1, len(tes)):
            assert max(tes[i][0], tes[j][0]) > min(tes[i][-1], tes[j][-1]), \
                "test windows of different origins overlap"
    return splits[:n_origins]


MIN_FRAUD_SUB = 100


def recent_index(y, n_rows, min_fraud=MIN_FRAUD_SUB):
    y = np.asarray(y)
    n = len(y)
    lo = max(0, n - n_rows)
    idx = np.arange(lo, n)
    n_f = int(y[lo:n].sum())
    if n_f < min_fraud and lo > 0:
        earlier = np.flatnonzero(y[:lo] > 0)
        need = min_fraud - n_f
        if len(earlier):
            idx = np.concatenate([earlier[-need:], idx])
    return idx


# model scorers
def fit_lgbm(Xtr, ytr, seed=42, weights=None, params=None):
    import lightgbm as lgb
    p = dict(objective="binary", learning_rate=0.05, num_leaves=63,
             min_child_samples=50, n_estimators=400, subsample=0.9,
             colsample_bytree=0.9, random_state=seed, n_jobs=4, verbose=-1)
    if params:
        p.update(params)
    m = lgb.LGBMClassifier(**p)
    m.fit(Xtr, ytr, sample_weight=weights)
    return m


def new_xgb(seed=42):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             random_state=seed, n_jobs=4, tree_method="hist",
                             eval_metric="logloss")


def fit_xgb(Xtr, ytr, seed=42, weights=None):
    m = new_xgb(seed)
    m.fit(Xtr, ytr, sample_weight=weights)
    return m


def fit_soft_vote(X, y, seed=42):
    from sklearn.ensemble import RandomForestClassifier
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("soft-vote window holds a single class")
    rf = RandomForestClassifier(n_estimators=80, n_jobs=4, random_state=seed)
    rf.fit(X, y)
    xb = fit_xgb(X, y, seed)
    return xb, rf


def soft_vote_proba(members, X):
    xb, rf = members
    if len(rf.classes_) < 2 or len(xb.classes_) < 2:
        raise ValueError("soft-vote member fitted on a single class")
    p = 0.5 * (xb.predict_proba(X)[:, 1] + rf.predict_proba(X)[:, 1])
    return np.asarray(p, dtype=np.float64)


def fit_mlp(Xtr, ytr, seed=42, weights=None):
    from sklearn.neural_network import MLPClassifier
    m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True,
                      random_state=seed)
    m.fit(Xtr, ytr)
    return m


def fit_senet_bilstm(Xtr, ytr, Xva, seed=42, hidden=64, epochs=3, lr=1e-3,
                     device=None):
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr)
    Xa = scaler.transform(Xtr).astype("float32")
    del Xtr
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = Xa.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(),
                nn.Conv1d(16, 32, 3, padding=1), nn.ReLU())
            self.lstm = nn.LSTM(32, hidden, batch_first=True, bidirectional=True)
            self.se = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden // 4),
                                    nn.ReLU(), nn.Linear(2 * hidden // 4, 2 * hidden),
                                    nn.Sigmoid())
            self.head = nn.Sequential(nn.Linear(2 * hidden, 1), nn.Sigmoid())

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.conv(x).permute(0, 2, 1)
            h, _ = self.lstm(x)
            g = self.se(h).mean(dim=1)
            pooled = (h * g.unsqueeze(1)).mean(dim=1)
            return self.head(pooled).squeeze(-1)

    torch.manual_seed(seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.BCELoss()
    Xi = torch.tensor(Xa, device=dev)
    yi = torch.tensor(ytr.astype("float32"), device=dev)
    n = len(Xa)
    bs = max(64, int(0.25 * 2**30 // max(d * 2 * hidden * 4, 1)))
    bs = min(bs, 4096)
    net.train()
    for _ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(Xi[idx])
            loss = lossf(out, yi[idx])
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(Xnew):
        Z = scaler.transform(Xnew).astype("float32")
        outs = []
        cs = max(64, int(0.25 * 2**30 // max(d * 2 * hidden * 4, 1)))
        for i in range(0, len(Z), cs):
            z = torch.tensor(Z[i:i + cs], device=dev)
            net.eval()
            outs.append(net(z).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros(0)

    return net, scaler, predict


# probability calibration
def isotonic(p_val, y_val, p_test):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
    iso.fit(p_val, y_val)
    return iso.predict(p_val), iso.predict(p_test)


def _pava_push(stack, v, w=1.0):
    cur_v, cur_w = float(v), float(w)
    while stack and stack[-1][0] > cur_v:
        tv, tw = stack.pop()
        cur_v = (tv * tw + cur_v * cur_w) / (tw + cur_w)
        cur_w += tw
    stack.append([cur_v, cur_w])


def _pava_list(vals):
    st = []
    for v in np.asarray(vals, float):
        _pava_push(st, v)
    return st


def _pava_reverse_list(vals):
    st = []
    for v in np.asarray(vals, float)[::-1]:
        cur_v, cur_w = float(v), 1.0
        while st and st[-1][0] < cur_v:
            tv, tw = stack_top = st.pop()
            cur_v = (tv * tw + cur_v * cur_w) / (tw + cur_w)
            cur_w += tw
        st.append([cur_v, cur_w])
    return st


def _band_at(pre_blocks, suf_blocks, lab):
    pooled, wp = float(lab), 1.0
    pl, sl = len(pre_blocks) - 1, 0
    while True:
        cs = suf_blocks[sl][0] if sl < len(suf_blocks) else None
        cp = pre_blocks[pl][0] if pl >= 0 else None
        viol_s = cs is not None and cs < pooled - 1e-12
        viol_p = cp is not None and cp > pooled + 1e-12
        if not (viol_s or viol_p):
            break
        if viol_s and (not viol_p or (pooled - cs) >= (cp - pooled)):
            v, w = suf_blocks[sl]
            pooled = (pooled * wp + v * w) / (wp + w)
            wp += w
            sl += 1
        else:
            v, w = pre_blocks[pl]
            pooled = (pooled * wp + v * w) / (wp + w)
            wp += w
            pl -= 1
    return pooled


def _venn_abers_python(p_cal, y_cal, p_test):
    p_cal = np.asarray(p_cal, float)
    y_cal = np.asarray(y_cal, float)
    p_test = np.asarray(p_test, float)
    o = np.argsort(p_cal, kind="mergesort")
    pv, yv = p_cal[o], y_cal[o]
    n = len(yv)
    idx = np.searchsorted(pv, p_test)
    out_p0 = np.empty(len(p_test))
    out_p1 = np.empty(len(p_test))
    if n == 0:
        out_p0[:] = 0.0
        out_p1[:] = 1.0
        return out_p0, out_p1

    class _Node:
        __slots__ = ("v", "w", "nxt")

        def __init__(self, v, w, nxt):
            self.v, self.w, self.nxt = v, w, nxt

    needed = set(int(i) for i in idx)
    boundaries = sorted(needed, reverse=True)
    suffix_at = {}
    rstack = []
    head = None
    for b in range(n, -1, -1):
        if b < n:
            cur_v, cur_w = float(yv[b]), 1.0
            while rstack and rstack[-1][0] < cur_v:
                rstack.pop()
                tv, tw = head.v, head.w
                cur_v = (tv * tw + cur_v * cur_w) / (tw + cur_w)
                cur_w += tw
                head = head.nxt
            node = _Node(cur_v, cur_w, head)
            rstack.append([cur_v, cur_w])
            head = node
        if boundaries and b == boundaries[0]:
            suffix_at[b] = head
            boundaries.pop(0)
            if not boundaries:
                break

    def _seam(pre_list, suf_chain, lab):
        pooled, wp = float(lab), 1.0
        pl = len(pre_list) - 1
        node = suf_chain
        while True:
            cs = node.v if node is not None else None
            cp = pre_list[pl][0] if pl >= 0 else None
            viol_s = cs is not None and cs < pooled - 1e-12
            viol_p = cp is not None and cp > pooled + 1e-12
            if not (viol_s or viol_p):
                break
            if viol_s and (not viol_p or (pooled - cs) >= (cp - pooled)):
                pooled = (pooled * wp + node.v * node.w) / (wp + node.w)
                wp += node.w
                node = node.nxt
            else:
                v, w = pre_list[pl]
                pooled = (pooled * wp + v * w) / (wp + w)
                wp += w
                pl -= 1
        return pooled

    prefix = []
    band = {}
    cur = 0
    for i in sorted(needed):
        while cur < i:
            _pava_push(prefix, yv[cur])
            cur += 1
        p0 = _seam(prefix, suffix_at.get(i, None), 0.0)
        p1 = _seam(prefix, suffix_at.get(i, None), 1.0)
        band[i] = (float(np.clip(p0, 0.0, 1.0)),
                   float(np.clip(max(p0, p1), 0.0, 1.0)))
    for k, i in enumerate(idx):
        out_p0[k], out_p1[k] = band[int(i)]
    return out_p0, out_p1


try:
    from numba import njit as _njit
except Exception:
    _njit = None

if _njit is not None:
    @_njit(cache=False)
    def _va_push(pv, pw, pt, cur_v):
        cur_w = 1.0
        while pt > 0 and pv[pt - 1] > cur_v:
            tv = pv[pt - 1]
            tw = pw[pt - 1]
            pt -= 1
            cur_v = (tv * tw + cur_v * cur_w) / (tw + cur_w)
            cur_w += tw
        pv[pt] = cur_v
        pw[pt] = cur_w
        return pt + 1

    @_njit(cache=False)
    def _va_seam(pv, pw, pt, nv, nw, nxt, node, lab):
        pooled = lab
        wp = 1.0
        pl = pt - 1
        while True:
            viol_s = False
            cs = 0.0
            if node >= 0:
                cs = nv[node]
                viol_s = cs < pooled - 1e-12
            viol_p = False
            cp = 0.0
            if pl >= 0:
                cp = pv[pl]
                viol_p = cp > pooled + 1e-12
            if not (viol_s or viol_p):
                break
            if viol_s and not viol_p:
                right = True
            elif viol_s and viol_p:
                right = (pooled - cs) >= (cp - pooled)
            else:
                right = False
            if right:
                v = nv[node]
                w = nw[node]
                pooled = (pooled * wp + v * w) / (wp + w)
                wp += w
                node = nxt[node]
            else:
                v = pv[pl]
                w = pw[pl]
                pooled = (pooled * wp + v * w) / (wp + w)
                wp += w
                pl -= 1
        return pooled

    @_njit(cache=False)
    def _va_core(yv, bnd_asc, idx, out_p0, out_p1):
        n = yv.shape[0]
        n_bnd = bnd_asc.shape[0]
        nv = np.empty(n)
        nw = np.empty(n)
        nxt = np.full(n, -1, np.int64)
        rs_v = np.empty(n)
        rs_w = np.empty(n)
        suf = np.full(n + 1, -1, np.int64)
        band0 = np.empty(n + 1)
        band1 = np.empty(n + 1)
        rt = 0
        head = -1
        bi = n_bnd - 1
        for b in range(n, -1, -1):
            if b < n:
                cur_v = yv[b]
                cur_w = 1.0
                while rt > 0 and rs_v[rt - 1] < cur_v:
                    rt -= 1
                    tv = nv[head]
                    tw = nw[head]
                    cur_v = (tv * tw + cur_v * cur_w) / (tw + cur_w)
                    cur_w += tw
                    head = nxt[head]
                nv[b] = cur_v
                nw[b] = cur_w
                nxt[b] = head
                rs_v[rt] = cur_v
                rs_w[rt] = cur_w
                rt += 1
                head = b
            while bi >= 0 and b == bnd_asc[bi]:
                suf[b] = head
                bi -= 1
            if bi < 0:
                break
        pv = np.empty(n)
        pw = np.empty(n)
        pt = 0
        cur = 0
        for k in range(n_bnd):
            i = bnd_asc[k]
            while cur < i:
                pt = _va_push(pv, pw, pt, yv[cur])
                cur += 1
            node = suf[i]
            p0 = _va_seam(pv, pw, pt, nv, nw, nxt, node, 0.0)
            p1 = _va_seam(pv, pw, pt, nv, nw, nxt, node, 1.0)
            c0 = 0.0 if p0 < 0.0 else (1.0 if p0 > 1.0 else p0)
            mx = p1 if p1 > p0 else p0
            c1 = 0.0 if mx < 0.0 else (1.0 if mx > 1.0 else mx)
            band0[i] = c0
            band1[i] = c1
        for k in range(idx.shape[0]):
            i = idx[k]
            out_p0[k] = band0[i]
            out_p1[k] = band1[i]

_VA_COMPILED = _njit is not None
_VA_ANNOUNCED = False


def venn_abers(p_cal, y_cal, p_test):
    global _VA_COMPILED, _VA_ANNOUNCED
    p_cal = np.asarray(p_cal, float)
    y_cal = np.asarray(y_cal, float)
    p_test = np.asarray(p_test, float)
    if len(y_cal) == 0:
        out_p0 = np.empty(len(p_test))
        out_p1 = np.empty(len(p_test))
        out_p0[:] = 0.0
        out_p1[:] = 1.0
        return out_p0, out_p1
    if _VA_COMPILED:
        try:
            o = np.argsort(p_cal, kind="mergesort")
            yv = np.ascontiguousarray(y_cal[o], dtype=np.float64)
            idx = np.searchsorted(p_cal[o], p_test).astype(np.int64)
            bnd = np.unique(idx)
            out_p0 = np.empty(len(p_test))
            out_p1 = np.empty(len(p_test))
            _va_core(yv, bnd, idx, out_p0, out_p1)
            if not _VA_ANNOUNCED:
                _VA_ANNOUNCED = True
                import numba
                print(f"[engine] venn_abers: compiled twin active (numba {numba.__version__}); "
                      f"arithmetic identical to the Python twin", flush=True)
            return out_p0, out_p1
        except Exception as ex:
            _VA_COMPILED = False
            print(f"[engine] venn_abers: the compiled twin is not used in this run "
                  f"({type(ex).__name__}); the Python twin runs")
    return _venn_abers_python(p_cal, y_cal, p_test)


# net benefit
def nb_of(alerts, y, amt, c_fp=5.0):
    tp = alerts & (y == 1)
    fp = alerts & (y == 0)
    return float(amt[tp].sum() - c_fp * fp.sum())


def nb_mean(alerts, y, amt, c_fp=5.0):
    return nb_of(alerts, y, amt, c_fp) / max(len(y), 1)


def global_tau_star(p_val, y_val, amt_val, c_fp=5.0, grid=None):
    grid = grid if grid is not None else np.unique(np.quantile(p_val, np.linspace(0.5, 0.9999, 400)))
    best_t, best_nb = 0.5, -np.inf
    yv, av = np.asarray(y_val), np.asarray(amt_val)
    for t in grid:
        al = p_val >= t
        nb = av[al & (yv == 1)].sum() - c_fp * (al & (yv == 0)).sum()
        if nb > best_nb:
            best_nb, best_t = nb, t
    return float(best_t)


def bayes_rule(p, amt, c_fp=5.0):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return (p * amt) >= (c_fp * (1 - p))


# amount thresholds
class TauA:

    def __init__(self, n_bands=10, min_frauds=30, c_fp=5.0, monotone=False):
        self.n_bands, self.min_frauds, self.c_fp = n_bands, min_frauds, c_fp
        self.monotone = monotone
        self.edges_ = None
        self.taus_ = None

    def fit(self, p_val, y_val, amt_val, grid=None):
        amt_val = np.asarray(amt_val, float)
        q = np.linspace(0, 1, self.n_bands + 1)
        edges = np.unique(np.quantile(amt_val, q))
        yv = np.asarray(y_val)
        lo = list(edges[:-1])
        hi = list(edges[1:])
        total_f = int(yv.sum())
        floor = max(4, min(self.min_frauds, int(np.ceil(0.15 * max(total_f, 1)))))
        bands = []
        i = 0
        nb_ = len(hi)
        while i < len(lo):
            j = i
            while j < nb_ - 1 and yv[(amt_val >= lo[i]) & (amt_val < hi[j + 1])].sum() < floor:
                j += 1
            bands.append((lo[i], hi[j], j == nb_ - 1))
            i = j + 1
        self.edges_ = [(bl, bh) for (bl, bh, _) in bands]
        self.closed_last_ = [cl for (_, _, cl) in bands]
        taus = []
        grid = grid if grid is not None else np.unique(np.quantile(p_val, np.linspace(0.3, 0.9999, 300)))
        for bi, (bl, bh) in enumerate(self.edges_):
            last = bi == len(self.edges_) - 1
            m = (amt_val >= bl) & (amt_val <= bh) if last else (amt_val >= bl) & (amt_val < bh)
            if m.sum() == 0 or yv[m].sum() == 0:
                taus.append(0.5)
                continue
            p_m, y_m, a_m = p_val[m], yv[m], amt_val[m]
            pos, neg = y_m == 1, y_m == 0
            best_t, best_nb = 0.5, -np.inf
            for t in grid:
                al = (p_m >= t)
                nb = a_m[al & pos].sum() - self.c_fp * (al & neg).sum()
                if nb > best_nb:
                    best_nb, best_t = nb, t
            taus.append(best_t)
        self.taus_ = np.array(taus)
        if self.monotone:
            from sklearn.isotonic import IsotonicRegression
            centers = np.array([0.5 * (b[0] + b[1]) for b in self.edges_])
            iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
            self.taus_ = iso.fit_transform(centers, self.taus_)
        return self

    def band_of(self, amt_test):
        amt_test = np.asarray(amt_test, float)
        idx = np.searchsorted(np.array([b[1] for b in self.edges_]), amt_test, side="left")
        return np.clip(idx, 0, len(self.edges_) - 1)

    def decide(self, p_test, amt_test):
        out = np.zeros(len(p_test), dtype=bool)
        b = self.band_of(amt_test)
        for j, t in enumerate(self.taus_):
            m = b == j
            out |= m & (p_test >= t)
        return out


def vcrc_threshold(p_val, y_val, amt_val, c_fp=5.0, budget=0.10, grid=None):
    grid = grid if grid is not None else np.unique(np.quantile(p_val, np.linspace(0.05, 0.9999, 400)))
    yv, av = np.asarray(y_val), np.asarray(amt_val)
    tot = av[yv == 1].sum()
    best_t, best_nb = 0.5, -np.inf
    for t in grid:
        al = p_val >= t
        miss = 1.0 - (av[al & (yv == 1)].sum() / max(tot, 1e-9))
        if miss > budget:
            break
        nb = av[al & (yv == 1)].sum() - c_fp * (al & (yv == 0)).sum()
        if nb > best_nb:
            best_nb, best_t = nb, t
    return float(best_t)


# evaluation metrics
def dr_at_fpr(p, y, amt, fpr=0.01):
    from sklearn.metrics import roc_curve
    fpr_t, tpr_t, thr = roc_curve(y, p)
    ok = fpr_t <= fpr
    if not ok.any():
        return 0.0
    k = np.argmax(fpr_t[ok])
    thr_k = thr[ok][k]
    al = p >= thr_k
    return float(amt[al & (y == 1)].sum() / max(amt[y == 1].sum(), 1e-9))


def prauc(p, y):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def auc(p, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def f1_of(alert, y):
    from sklearn.metrics import f1_score
    return float(f1_score(y, np.asarray(alert).astype(int), zero_division=0))


def miss_rate(alerts, y, amt):
    tot = amt[y == 1].sum()
    if tot <= 0:
        return 0.0
    caught = amt[alerts & (y == 1)].sum()
    return float(1.0 - caught / tot)
