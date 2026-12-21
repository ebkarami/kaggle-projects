"""VARIANT 2 (lean view) -- Novartis breast cancer progression (Kaggle: novartis-breastcancer).

Same pipeline as novartis_solution.py (scored 0.71) with two changes for diversity / extra shift-robustness:
  * LEAN feature view: baseline + prior-therapy + ECOG only. Vitals (VS), ECG and questionnaire (QS) summaries are
    dropped entirely -- they depend on visit schedules, which differ between registry (type 2) and trial (type 1).
    In CV on type-2 patients this view scored higher than the full view (0.642 vs 0.637) with 61 vs 126 features.
  * different seeds and slightly flatter model weights, so its errors are not a copy of variant 1.
Domain-robust survival ensemble.

Metric: domain-stratified Harrell C-index over STUDYTYPE 1 (trial) and 2 (registry). Train has ONLY type 2,
so the design goal is robustness to the type-1 shift. Ideas adapted from the public notebook
"Novartis | LB 0.71 | Multi-View Survival Ensemble" (monya1); implementation here is our own:
  * no protocol-driven features (visit counts, SAECOUNT/CTCCOUNT/MHCOUNT/CMCOUNT, sparse flag columns)
  * time-to-event models with different losses (XGB Cox, XGB AFT, ridge Cox, pairwise-C surrogate,
    martingale-residual regressors) rank-averaged
  * predictions are ranked WITHIN each STUDYTYPE of the test set before averaging
Needs: numpy, pandas, scipy, scikit-learn, xgboost (all preinstalled on Kaggle).
Paths: Kaggle defaults; override with env vars DATA_DIR / OUT_DIR / N_REPS.
"""
import os, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
warnings.filterwarnings("ignore")

D = os.environ.get("DATA_DIR", "/kaggle/input/competitions/novartis-breastcancer")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_REPS = int(os.environ.get("N_REPS", "5"))
SEED = 7
os.makedirs(OUT, exist_ok=True)
ID = "USUBJID"

# ============================================================== features
SPARSE = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
PROTOCOL = ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT")

def agg_visits(df, day, cols, pre, stats=("first", "last", "mean"), delta=True):
    df = df.sort_values([ID, day]); g = df.groupby(ID); d = {}
    for c in cols:
        if "first" in stats: d[f"{pre}_{c}_first"] = g[c].first()
        if "last" in stats: d[f"{pre}_{c}_last"] = g[c].last()
        if "mean" in stats: d[f"{pre}_{c}_mean"] = g[c].mean()
        if "max" in stats: d[f"{pre}_{c}_max"] = g[c].max()
        if delta: d[f"{pre}_{c}_delta"] = g[c].last() - g[c].first()
    return pd.DataFrame(d)

def build(df, p):
    base_cols = [c for c in df.columns if c not in PROTOCOL and not c.startswith(SPARSE)]
    out = df[[ID] + base_cols].copy()
    if "HISTGRAD" in out: out.loc[out.HISTGRAD == 99, "HISTGRAD"] = np.nan        # 99 = unknown
    out["meta_site_count"] = out[[f"METALOC{i}" for i in range(1, 7)]].fillna(0).sum(axis=1)
    out["stage_diff"] = out.STAGEBSL - out.STAGEINIT
    out["p_dx_days"] = -out.STAGEINITDAY                                           # days since diagnosis

    ec = pd.read_csv(f"{p}/ECOG.csv").sort_values([ID, "ECOGDAY"])
    g = ec.groupby(ID)
    near0 = ec.assign(a=ec.ECOGDAY.abs()).sort_values("a").groupby(ID).first().ECOG   # ECOG closest to day 0
    f = pd.DataFrame({"e_base": near0, "e_last": g.ECOG.last(), "e_max": g.ECOG.max(), "e_mean": g.ECOG.mean()})
    f["e_delta"] = f.e_last - g.ECOG.first(); f["e_worse"] = (f.e_delta > 0).astype(float).where(f.e_last.notna())
    out = out.merge(f, on=ID, how="left")

    vs = pd.read_csv(f"{p}/VS.csv")
    vs["BMI"] = vs.WEIGHT / ((vs.HEIGHT / 100.0) ** 2).replace(0, np.nan)
    vs["PP"] = vs.SYSBP - vs.DIABP; vs["MAP"] = vs.DIABP + vs.PP / 3.0
    f = agg_visits(vs, "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI", "PP", "MAP"], "v")
    f["v_wpct"] = (f.v_WEIGHT_last - f.v_WEIGHT_first) / f.v_WEIGHT_first.replace(0, np.nan)
    out = out.merge(f, on=ID, how="left")
    out = out.merge(agg_visits(pd.read_csv(f"{p}/ECG.csv"), "ECGDAY",
                               ["QTCFTIME", "QTINTERV", "EGHEARTRAT", "RRINTERV"], "g", ("first", "last", "mean", "max"), False),
                    on=ID, how="left")
    for fn, cols in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
        out = out.merge(agg_visits(pd.read_csv(f"{p}/{fn}.csv"), "QSDAY", cols, "q"), on=ID, how="left")

    pm = pd.read_csv(f"{p}/PriorMED.csv"); g = pm.groupby(ID); k = pm[ID]
    f = pd.DataFrame({"m_n": g.size(), "m_nclass": g.PTMEDNAM.nunique(),
        "m_reas_prog": (pm.PTMEDREAS == 1).groupby(k).sum(), "m_resp_pd": (pm.PTMEDBRESP == 4).groupby(k).sum(),
        "m_resp_best": g.PTMEDBRESP.min(), "m_last_end": -g.PTMEDENDDAY.max(), "m_first_start": -g.PTMEDSTARTDAY.min(),
        "m_last_start": -g.PTMEDSTARTDAY.max(),
        "m_ongoing": (pm.PTMEDENDDAY.isna() | (pm.PTMEDENDDAY > 0)).groupby(k).sum(),
        "m_recent_met": ((pm.PTMEDSET == 3) & (pm.PTMEDSTARTDAY > -730)).groupby(k).sum()})
    for c in range(1, 7): f[f"m_cls{c}"] = (pm.PTMEDNAM == c).groupby(k).sum()
    for c in (1, 2, 3): f[f"m_set{c}"] = (pm.PTMEDSET == c).groupby(k).sum()
    out = out.merge(f, on=ID, how="left")

    pr = pd.read_csv(f"{p}/PriorRAD.csv"); g = pr.groupby(ID)
    f = pd.DataFrame({"r_n": g.size(), "r_last_end": -g.RADIOENDDAY.max(), "r_first_start": -g.RADIOSTARTDAY.min()})
    for c in (1, 2, 3): f[f"r_set{c}"] = (pr.RADIOSET == c).groupby(pr[ID]).sum()
    out = out.merge(f, on=ID, how="left")

    ps = pd.read_csv(f"{p}/PriorSUR.csv"); g = ps.groupby(ID)
    f = pd.DataFrame({"s_n": g.size(), "s_last": -g.SURGERYDAY.max(), "s_first": -g.SURGERYDAY.min(),
                      "s_resid": (ps.SURGERYRESIDIS == 1).groupby(ps[ID]).sum()})
    out = out.merge(f, on=ID, how="left")

    for c in [c for c in out if c.startswith(("m_n", "m_cls", "m_set", "m_reas", "m_resp_pd", "m_ongoing",
                                              "m_recent", "r_n", "r_set", "s_n", "s_resid"))]:
        out[c] = out[c].fillna(0)                                                  # "no prior therapy" = 0 events
    out["n_prior_any"] = out.m_n + out.r_n + out.s_n
    out["p_hist_days"] = out[["p_dx_days", "m_first_start", "r_first_start", "s_first"]].max(axis=1)
    return out

train = pd.read_csv(f"{D}/train.csv"); test = pd.read_csv(f"{D}/test.csv")
Ftr, Fte = build(train, f"{D}/train"), build(test, f"{D}/test").reindex(columns=None)
Fte = Fte.reindex(columns=Ftr.columns)
# keep features that actually vary (>= 10 patients differ from the most common value)
VISIT_PREFIX = ("v_", "g_", "q_")                       # vitals, ECG, questionnaires: schedule-dependent -> excluded
keep = [c for c in Ftr.columns if c != ID and not c.startswith(VISIT_PREFIX) and Ftr[c].nunique(dropna=True) > 1
        and (Ftr[c].fillna(0) != Ftr[c].fillna(0).mode().iloc[0]).sum() >= 10]
CORE = Ftr[keep].astype(float).reset_index(drop=True); CORE_T = Fte[keep].astype(float).reset_index(drop=True)
clin = [c for c in keep if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_", "STAGE", "META", "HIST", "THERAPY", "AGE", "REC"))]
CLIN, CLIN_T = CORE[clin], CORE_T[clin]
T = train.PROGRESSDAY.to_numpy(float); E = train.PROGRESS.to_numpy(int)
print(f"features (lean) -> CLIN {CLIN.shape[1]} | CORE {CORE.shape[1]} | train {len(train)} | test {len(test)}")
if "STUDYTYPE" in test: print("test STUDYTYPE counts:", test.STUDYTYPE.value_counts().to_dict(), "(train: only type 2)")

# ============================================================== utilities
def cindex(t, r, e):
    comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    conc = (r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :])
    return (conc * comp).sum() / comp.sum()

def prep_fit(X, clip=True):
    med = X.median(); miss = [c for c in X if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(.01), X.quantile(.99)
    Z = X.fillna(med); Z = Z.clip(lo, hi, axis=1) if clip else Z
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    return dict(med=med, miss=miss, lo=lo, hi=hi, mu=Z.mean(), sd=Z.std().replace(0, 1), clip=clip)

def prep_apply(s, X):
    Z = X.fillna(s["med"]); Z = Z.clip(s["lo"], s["hi"], axis=1) if s["clip"] else Z
    Z = pd.concat([Z, X[s["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - s["mu"]) / s["sd"]).fillna(0).to_numpy(float)

def fit_cox_ridge(Z, t, e, l2=1.0):                       # Breslow partial likelihood, L2 penalty
    o = np.argsort(t); Z, t, e = Z[o], t[o], e[o]; first = np.searchsorted(t, t, "left"); n = len(t)
    def f(b):
        eta = np.clip(Z @ b, -30, 30); w = np.exp(eta)
        S = np.cumsum(w[::-1])[::-1]; Tm = np.cumsum((w[:, None] * Z)[::-1], axis=0)[::-1]
        den = S[first][e == 1]
        ll = (eta[e == 1] - np.log(den)).sum()
        grad = (Z[e == 1] - Tm[first][e == 1] / den[:, None]).sum(0)
        return -ll / n + 0.5 * l2 * b @ b, -grad / n + l2 * b
    return minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x

def fit_pair_risk(Z, t, e, l2=1.5):                       # logistic surrogate of the concordance index
    i, j = np.where((t[:, None] < t[None, :]) & (e[:, None] == 1))
    def f(w):
        s = Z @ w; d = s[j] - s[i]; g = expit(d) / len(i)
        grad = np.bincount(j, g, len(t)) - np.bincount(i, g, len(t))
        return np.logaddexp(0, d).mean() + 0.5 * l2 * w @ w, Z.T @ grad + l2 * w
    return minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x

def martingale(t, e):                                     # Nelson-Aalen martingale residuals as a regression target
    ut = np.unique(t); d = np.array([e[t == u].sum() for u in ut]); nr = np.array([(t >= u).sum() for u in ut])
    return e - np.cumsum(d / nr)[np.searchsorted(ut, t)]

XGB = dict(eta=0.02, max_depth=2, subsample=0.8, min_child_weight=8, reg_lambda=6.0, verbosity=0)
y_cox = np.where(E == 1, T, -T)

def fit_predict_all(tr, Xc_tr, Xcl_tr, Xc_te, Xcl_te, seed, rounds=(300, 350)):
    """Fit all members on rows `tr` of the training data; return {name: risk score for the given eval frames}."""
    st = prep_fit(Xc_tr); Ztr, Zte = prep_apply(st, Xc_tr), prep_apply(st, Xc_te)
    P = {}
    P["xgb_clin"] = xgb.train({**XGB, "objective": "survival:cox", "colsample_bynode": 0.5, "seed": seed},
                              xgb.DMatrix(Xcl_tr.values, label=y_cox[tr]), rounds[0]
                              ).predict(xgb.DMatrix(Xcl_te.values), output_margin=True)
    d = xgb.DMatrix(Xc_tr.values); d.set_float_info("label_lower_bound", T[tr])
    d.set_float_info("label_upper_bound", np.where(E[tr] == 1, T[tr], np.inf))
    P["xgb_aft"] = -xgb.train({**XGB, "objective": "survival:aft", "eval_metric": "aft-nloglik",
                               "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2,
                               "colsample_bynode": 0.4, "seed": seed}, d, rounds[1]).predict(xgb.DMatrix(Xc_te.values))
    P["cox_ridge"] = Zte @ fit_cox_ridge(Ztr, T[tr], E[tr])
    P["pair_risk"] = Zte @ fit_pair_risk(Ztr, T[tr], E[tr])
    mart = martingale(T[tr], E[tr]); snc = prep_fit(Xc_tr, clip=False)
    P["et_mart"] = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=20, max_features=0.3, n_jobs=-1,
                                       random_state=seed).fit(prep_apply(snc, Xc_tr), mart).predict(prep_apply(snc, Xc_te))
    P["ridge_mart"] = RidgeCV(alphas=np.logspace(0, 4, 15)).fit(Ztr, mart).predict(Zte)
    return P

WEIGHTS = {"xgb_clin": .17, "xgb_aft": .19, "pair_risk": .18, "cox_ridge": .16, "et_mart": .16, "ridge_mart": .14}
MODELS = list(WEIGHTS)
r01 = lambda v: rankdata(v) / len(v)

# ============================================================== CV (honest estimate + bagged test predictions)
strat = E * 4 + pd.qcut(T, 4, labels=False)
oof = {m: np.zeros((N_REPS, len(train))) for m in MODELS}
cv_test = {m: np.zeros(len(test)) for m in MODELS}
for rep in range(N_REPS):
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + rep * 100).split(CORE, strat)):
        # evaluate on the validation fold and the real test set in one pass
        Xe = pd.concat([CORE.iloc[va], CORE_T]); Xle = pd.concat([CLIN.iloc[va], CLIN_T])
        P = fit_predict_all(tr, CORE.iloc[tr], CLIN.iloc[tr], Xe, Xle, SEED + rep * 10 + fold)
        for m in MODELS:
            oof[m][rep, va] = P[m][:len(va)]; cv_test[m] += P[m][len(va):] / (N_REPS * 5)
for m in MODELS: print(f"CV C-index {m:10s}: {np.mean([cindex(T, oof[m][r], E) for r in range(N_REPS)]):.4f}")
ens = [cindex(T, sum(w * r01(oof[m][r]) for m, w in WEIGHTS.items()), E) for r in range(N_REPS)]
print(f"CV C-index ENSEMBLE  : {np.mean(ens):.4f} +/- {np.std(ens):.4f}   (type-2 patients only)")

# ============================================================== full-train fit + domain-stratified submission
full = fit_predict_all(np.arange(len(train)), CORE, CLIN, CORE_T, CLIN_T, 999, rounds=(320, 380))
dom = test.STUDYTYPE.to_numpy() if "STUDYTYPE" in test else np.zeros(len(test))
pred = np.zeros(len(test))
for s in np.unique(dom):                                   # rank within each study type, then blend
    mk = dom == s
    pred[mk] = sum(w * (0.5 * r01(cv_test[m][mk]) + 0.5 * r01(full[m][mk])) for m, w in WEIGHTS.items())
sub = pd.read_csv(f"{D}/sample_submission.csv")
sub["prediction"] = pd.Series(pred, index=test[ID]).reindex(sub[ID]).values       # higher = higher risk
assert sub.prediction.notna().all() and np.isfinite(sub.prediction).all()
sub.to_csv(f"{OUT}/submission.csv", index=False)
print(sub.head(), "\nsaved", f"{OUT}/submission.csv")
