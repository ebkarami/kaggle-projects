"""Novartis breast cancer (Kaggle: novartis-breastcancer) -- survival-model solution.

Metric: domain-stratified Harrell C-index -> we need a RISK SCORE (higher = progresses sooner),
so we model time-to-progression (PROGRESSDAY, PROGRESS) instead of the binary label.

Runs as-is in a Kaggle notebook. Override paths with env vars DATA_DIR / OUT_DIR.
Models: ridge Cox (pure numpy/scipy, always available) + scikit-survival GBSA / Coxnet / RSF
if `scikit-survival` is installed (the script tries `pip install scikit-survival` once).
"""
import os, re, sys, subprocess, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore")

D = os.environ.get("DATA_DIR", "/kaggle/input/competitions/novartis-breastcancer")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
ID = "USUBJID"

# ------------------------------------------------------------------ optional scikit-survival
try:
    import sksurv  # noqa
except ImportError:
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-survival"],
                       check=True, timeout=600)
        import sksurv  # noqa
    except Exception:
        sksurv = None
if sksurv is not None:
    from sksurv.util import Surv
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis
print("scikit-survival:", "available" if sksurv is not None else "NOT available (ridge Cox only)")

# ------------------------------------------------------------------ features
def build(split):
    p = f"{D}/{split}"
    base = pd.read_csv(f"{D}/{split}.csv").set_index(ID)
    F = pd.DataFrame(index=base.index)
    med, rad, sur = (pd.read_csv(f"{p}/{n}.csv") for n in ("PriorMED", "PriorRAD", "PriorSUR"))
    med["dur"] = med.PTMEDENDDAY - med.PTMEDSTARTDAY
    rad["dur"] = rad.RADIOENDDAY - rad.RADIOSTARTDAY
    g = med.groupby(ID)
    F["med_n"] = g.size(); F["med_last_end"] = g.PTMEDENDDAY.max(); F["med_first_start"] = g.PTMEDSTARTDAY.min()
    F["med_last_start"] = g.PTMEDSTARTDAY.max(); F["med_dur_sum"] = g.dur.sum(); F["med_dur_max"] = g.dur.max()
    F["med_maxset"] = g.PTMEDSET.max(); F["med_nnam"] = g.PTMEDNAM.nunique()
    F["med_resp_mean"] = g.PTMEDBRESP.mean(); F["med_reas_mean"] = g.PTMEDREAS.mean()
    F["med_span"] = F.med_last_end - F.med_first_start
    for k in range(1, 8):
        F[f"med_nam{k}"] = g.PTMEDNAM.apply(lambda s, k=k: (s == k).sum())
    g = rad.groupby(ID)
    F["rad_n"] = g.size(); F["rad_last_end"] = g.RADIOENDDAY.max(); F["rad_first"] = g.RADIOSTARTDAY.min()
    F["rad_dur"] = g.dur.sum(); F["rad_nloc"] = g.RADIOLOC.nunique()
    g = sur.groupby(ID)
    F["sur_n"] = g.size(); F["sur_last"] = g.SURGERYDAY.max(); F["sur_first"] = g.SURGERYDAY.min()
    F["sur_resid"] = g.SURGERYRESIDIS.max()
    F["last_any_therapy"] = F[["med_last_end", "rad_last_end", "sur_last"]].max(axis=1)
    F["first_any_therapy"] = F[["med_first_start", "rad_first", "sur_first"]].min(axis=1)
    # on-study (first ~100 days) visit tables: first + mean value per patient
    for t, c, pre in [("ECG", "ECGDAY", "ecg"), ("ECOG", "ECOGDAY", "ecog"), ("QS1", "QSDAY", "qs1"),
                      ("QS2", "QSDAY", "qs2"), ("VS", "VSTESTDAY", "vs")]:
        x = pd.read_csv(f"{p}/{t}.csv").sort_values([ID, c]); g = x.groupby(ID)
        F[f"{pre}_n"] = g.size()
        for v in [v for v in x.columns if v not in (ID, c)]:
            F[f"{pre}_{v}_first"] = g[v].first(); F[f"{pre}_{v}_mean"] = g[v].mean()
    F["bmi"] = F.vs_WEIGHT_mean / (F.vs_HEIGHT_mean / 100) ** 2
    X = base.drop(columns=[c for c in ("PROGRESS", "PROGRESSDAY") if c in base]).join(F)
    # collapse the very sparse per-category flag columns into counts
    X["n_sae"] = base.filter(like="SAESOC_").notna().sum(axis=1)
    for pre in ("CTCSOC_", "MHSOC_", "CMATC_"):
        X["n_" + pre] = base.filter(like=pre).sum(axis=1)
    sparse = r"(SAESOC|SAEHLG|CTCSOC|CTCHLG|MHSOC|MHHLG|CMATC)_"
    X = X[[c for c in X.columns if not re.match(sparse, c)]]
    return X

train_raw = pd.read_csv(f"{D}/train.csv").set_index(ID)
Xtr, Xte = build("train"), build("test")
keep = Xtr.notna().any() & (Xtr.nunique() > 1)       # drops constants (e.g. STUDYTYPE is 2 for all train rows)
Xtr = Xtr.loc[:, keep]; Xte = Xte.reindex(columns=Xtr.columns)
event = train_raw.loc[Xtr.index, "PROGRESS"].values.astype(bool)
time = train_raw.loc[Xtr.index, "PROGRESSDAY"].values.astype(float)
print("train", Xtr.shape, "test", Xte.shape, "events", event.mean().round(3))
if "STUDYTYPE" in pd.read_csv(f"{D}/test.csv"):
    print("test STUDYTYPE counts:", pd.read_csv(f"{D}/test.csv").STUDYTYPE.value_counts().to_dict(),
          "(train is only type 2: domain shift)")

# ------------------------------------------------------------------ metric (Harrell C, higher score = higher risk)
def cindex(ev, t, risk):
    ti, tj = t[:, None], t[None, :]
    comp = (ti < tj) & ev[:, None]                         # i had the event first -> comparable pair
    conc = (risk[:, None] > risk[None, :]) * 1.0 + (risk[:, None] == risk[None, :]) * 0.5
    return (conc * comp).sum() / comp.sum()

# ------------------------------------------------------------------ ridge Cox (numpy)
class RidgeCox:
    def __init__(self, lam=0.05): self.lam = lam
    def fit(self, X, ev, t):
        o = np.argsort(t); X, ev, t = X[o], ev[o], t[o]
        first = np.searchsorted(t, t, "left")             # start of each risk set (ties -> Breslow)
        n, p = X.shape
        def f(b):
            eta = np.clip(X @ b, -30, 30); w = np.exp(eta)
            S = np.cumsum(w[::-1])[::-1]; T = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1]
            den = S[first]
            ll = (eta[ev] - np.log(den[ev])).sum()
            grad = (X[ev] - T[first][ev] / den[ev, None]).sum(axis=0)
            return -ll / n + 0.5 * self.lam * b @ b, -grad / n + self.lam * b
        self.b = minimize(f, np.zeros(p), jac=True, method="L-BFGS-B").x
        return self
    def predict(self, X): return X @ self.b

# ------------------------------------------------------------------ model zoo: each returns a risk score
def fit_predict(name, A, ev, t, B, seed=0):
    if name == "ridgecox":
        return RidgeCox(0.05).fit(A, ev, t).predict(B)
    y = Surv.from_arrays(ev, t)
    if name == "gbsa":
        m = GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.03, max_depth=2,
                                             subsample=0.7, random_state=seed).fit(A, y)
        return m.predict(B)
    if name == "gbsa1":      # depth-1 (additive) boosted Cox: smoother, adds diversity
        m = GradientBoostingSurvivalAnalysis(n_estimators=400, learning_rate=0.03, max_depth=1,
                                             subsample=0.7, random_state=seed).fit(A, y)
        return m.predict(B)
    if name == "coxnet":
        m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=30).fit(A, y)
        return m.predict(B, alpha=m.alphas_[len(m.alphas_) // 2])
    if name == "rsf":
        m = RandomSurvivalForest(n_estimators=300, min_samples_leaf=15, max_features="sqrt",
                                 n_jobs=-1, random_state=seed).fit(A, y)
        return m.predict(B)

MODELS = ["ridgecox"] + (["gbsa", "gbsa1", "coxnet", "rsf"] if sksurv is not None else [])
def prep(tr_df, te_df):
    imp = SimpleImputer(strategy="median").fit(tr_df)
    sc = StandardScaler().fit(imp.transform(tr_df))
    f = lambda d: np.clip(sc.transform(imp.transform(d)), -5, 5)
    return f(tr_df), f(te_df)
def rank01(v): return (rankdata(v) - 1) / (len(v) - 1)

# ------------------------------------------------------------------ cross-validation
Xv = Xtr.values
oof = {m: np.zeros(len(time)) for m in MODELS}
for a, b in KFold(5, shuffle=True, random_state=1).split(Xv):
    A, B = prep(Xtr.iloc[a], Xtr.iloc[b])
    for m in MODELS:
        oof[m][b] = fit_predict(m, A, event[a], time[a], B)
for m in MODELS: print(f"CV C-index {m:9s}: {cindex(event, time, oof[m]):.4f}")
ens_oof = sum(rank01(oof[m]) for m in MODELS)
print(f"CV C-index ensemble : {cindex(event, time, ens_oof):.4f}")

# ------------------------------------------------------------------ final fit + submission
A, B = prep(Xtr, Xte)
preds = []
for m in MODELS:
    seeds = range(5) if m in ("gbsa", "gbsa1", "rsf") else [0]
    preds.append(rank01(np.mean([fit_predict(m, A, event, time, B, s) for s in seeds], axis=0))
                 if len(Xte) > 1 else np.mean([fit_predict(m, A, event, time, B, s) for s in seeds], axis=0))
risk = np.mean(preds, axis=0)

sub = pd.read_csv(f"{D}/sample_submission.csv")
sub["prediction"] = pd.Series(risk, index=Xte.index).reindex(sub[ID]).values   # higher = higher risk (earlier progression)
sub.to_csv(f"{OUT}/submission.csv", index=False)
print(sub.head())
