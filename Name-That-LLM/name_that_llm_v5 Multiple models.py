"""
Name That LLM - v10  (offline-safe; needs a GPU notebook + one or more LLMs attached under Add Input -> Models, Transformers framework)

Base models (no prompt grouping, no assignment: those hurt on the hidden test):
  A   LogisticRegression on sparse TF-IDF (word + char + opener/closer blocks)
  B   LogisticRegression on dense SVD + style features
  C1  LogisticRegression on distorted text (top-400 words, word 1-4 grams)
  C3  LogisticRegression on distorted text (top-300 words, char 2-5 grams)
For EVERY attached LLM that matches LLM_HINTS (one per hint; qwen3, llama, gemma, ...), if a GPU is available:
  L_<name>  standardized LogisticRegression on mean-pooled hidden states (two middle layers)
  P_<name>  HistGradientBoosting on perplexity-style statistics + style features
An LLM that fails to load is skipped; the rest still run.
Final = logistic-regression stack of all models if CV says it beats the best single model, else the best single model.
If the LLM cannot be used for any reason (no GPU, no model, error), v9 behaves like v7/v8 without it.
"""
import os
import re
import time
import traceback
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

INPUT_ROOT = os.environ.get("NTL_INPUT", "/kaggle/input")
OUT_DIR = os.environ.get("NTL_OUT", "/kaggle/working")
BUNDLE_NAME = "name_that_llm_bundle.joblib"

RUN_CV = True          # CV chooses stack-vs-single; False = A alone (faster)
SAVE_BUNDLE = False    # True = also save a bundle for a predict-only notebook
HEAD_TAIL = 150        # characters used for opener / closer features
HT_W = 0.3             # weight of opener/closer blocks vs word/char blocks (0 = drop them)

# ---- LLM feature settings ----
USE_LLM = True
LLM_DIRS = []          # explicit model folders (each containing config.json); empty = auto-search under INPUT_ROOT
LLM_HINTS = ["qwen3", "llama", "gemma", "phi3", "phi4", "smollm", "mistral", "olmo", "deepseek"]
                       # one model is picked per hint (matched against the folder path ignoring - _ . and spaces)
LLM_EXCLUDE = ("embedding", "rerank", "keras", "qwen35", "qwen3vl", "paligemma", "llava", "vision",
               "gguf", "awq", "gptq", "int4", "int8")
LLM_MAX_GB = 4.0       # per hint, prefer the largest model whose weight files fit under this size
LLM_HARD_GB = 9.0      # never use a model whose weight files exceed this (too slow / too big for a T4)
LLM_LAYERS = (0.5, 0.75)  # fractions of depth whose hidden states are mean-pooled
LLM_MAXLEN = 512       # tokens per text
LLM_BATCH = 8
LLM_ALLOW_CPU = bool(os.environ.get("NTL_ALLOW_CPU"))  # CPU is far too slow for real data; for testing only

T0 = time.time()


def tick(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- helpers
def find_file(name, preferred=()):
    for p in preferred:
        if os.path.exists(p):
            return p
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if name in files:
            return os.path.join(root, name)
    return None


def style(t):
    L = max(len(t), 1)
    words = t.split()
    sents = [s for s in re.split(r"[.!?]+\s", t) if s.strip()]
    nw = max(len(words), 1)
    f = [np.log1p(L), np.log1p(nw), t.count("\n") / L * 100, t.count("\n\n") / L * 100,
         np.mean([len(w) for w in words]) if words else 0,
         nw / max(len(sents), 1), len(set(w.lower() for w in words)) / nw,
         sum(c.isupper() for c in t) / L, sum(c.isdigit() for c in t) / L,
         sum(ord(c) > 127 for c in t) / L]
    for ch in [",", ".", ";", ":", "!", "?", "—", "–", "-", "*", "#", "(", '"', "'", "“", "’", "…", "`"]:
        f.append(t.count(ch) / L * 100)
    return f


_TOK = re.compile(r"\w+|[^\w\s]|\s+")


def top_words(texts, N):
    c = Counter()
    for t in texts:
        c.update(set(w.lower() for w in re.findall(r"\w+", t)))
    return set(w for w, _ in c.most_common(N))


def distort(t, keep):
    """Keep frequent words and all punctuation/whitespace; mask other words to a shape token."""
    out = []
    for tok in _TOK.findall(t):
        if tok[0].isalnum() or tok[0] == "_":
            if tok.lower() in keep:
                out.append(tok)
            elif tok.isdigit():
                out.append("ZZn")
            elif tok[0].isupper():
                out.append("ZZW")
            else:
                out.append("ZZw")
        else:
            out.append(tok)
    return "".join(out)


DISTORT_CFGS = {
    "C1": dict(N=400, analyzer="word", ngram=(1, 4), max_features=150_000),
    "C3": dict(N=300, analyzer="char", ngram=(2, 5), max_features=200_000),
}
BASE_FEATS = {"A": "Xs", "B": "Dn", "C1": "C1", "C3": "C3"}


def model_feats(labels):
    d = dict(BASE_FEATS)
    for lb in labels:
        d["L_" + lb] = "H_" + lb
        d["P_" + lb] = "PF_" + lb
    return d


def new_distort_vec(cfg):
    kw = dict(analyzer=cfg["analyzer"], ngram_range=cfg["ngram"], min_df=2, sublinear_tf=True,
              lowercase=False, max_features=cfg["max_features"])
    if cfg["analyzer"] == "word":
        kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
    return TfidfVectorizer(**kw)


def new_vectorizers():
    tok = r"(?u)\b\w+\b|[^\w\s]"
    return dict(
        word=TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                             lowercase=False, token_pattern=tok, max_features=200_000),
        char=TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3, sublinear_tf=True,
                             lowercase=False, max_features=300_000),
        head_c=TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3, sublinear_tf=True,
                               lowercase=False, max_features=60_000),
        tail_c=TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3, sublinear_tf=True,
                               lowercase=False, max_features=60_000),
        head_w=TfidfVectorizer(analyzer="word", ngram_range=(1, 3), min_df=2, sublinear_tf=True,
                               lowercase=False, token_pattern=tok, max_features=40_000),
    )


def sparse_feats(vecs, texts, fit):
    heads = [t.strip()[:HEAD_TAIL] for t in texts]
    tails = [t.strip()[-HEAD_TAIL:] for t in texts]
    src = dict(word=texts, char=texts, head_c=heads, tail_c=tails, head_w=heads)
    parts = []
    for name in ["word", "char", "head_c", "tail_c", "head_w"]:
        is_ht = name.startswith(("head", "tail"))
        if is_ht and HT_W == 0:
            continue
        v = vecs[name]
        M = v.fit_transform(src[name]) if fit else v.transform(src[name])
        parts.append(M * HT_W if is_ht else M)
    return hstack(parts).tocsr()


def build_features(texts, state, fit):
    """Return dict of feature matrices; `state` holds the fitted transformers."""
    if fit:
        state["vecs"] = new_vectorizers()
        state["keep"], state["vecC"] = {}, {}
    Xs = sparse_feats(state["vecs"], texts, fit)
    S = np.array([style(t) for t in texts])
    if fit:
        nc = max(2, min(256, Xs.shape[1] - 1, len(texts) - 1))
        state["svd"] = TruncatedSVD(nc, random_state=0)
        state["scaler"] = StandardScaler()
        Z = state["svd"].fit_transform(Xs)
        Dn = state["scaler"].fit_transform(np.hstack([Z, S]))
    else:
        Dn = state["scaler"].transform(np.hstack([state["svd"].transform(Xs), S]))
    feats = {"Xs": Xs, "Dn": Dn, "S": S}
    for name, cfg in DISTORT_CFGS.items():
        if fit:
            state["keep"][name] = top_words(texts, cfg["N"])
            state["vecC"][name] = new_distort_vec(cfg)
        d = [distort(t, state["keep"][name]) for t in texts]
        vec = state["vecC"][name]
        feats[name] = vec.fit_transform(d) if fit else vec.transform(d)
    return feats


def attach_llm(feats, label, H, PP):
    feats["H_" + label] = H
    feats["PF_" + label] = np.hstack([PP, feats["S"]])


def new_model(name):
    if name == "B":
        return LogisticRegression(C=0.3, max_iter=500)
    if name.startswith("L_"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=300))
    if name.startswith("P_"):
        return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=150, max_leaf_nodes=8,
                                              min_samples_leaf=10, l2_regularization=1.0,
                                              early_stopping=False, random_state=0)
    return LogisticRegression(C=10, max_iter=300, tol=1e-3, solver="saga")


def logp(model, X):
    if hasattr(model, "predict_log_proba"):
        return model.predict_log_proba(X)
    return np.log(np.clip(model.predict_proba(X), 1e-9, 1.0))


# ---------------------------------------------------------------- LLM features
def _norm(s):
    return re.sub(r"[-_.\s]", "", s.lower())


def find_llm_dirs():
    """[(label, path), ...]: one model per hint in LLM_HINTS (or the explicit LLM_DIRS)."""
    if LLM_DIRS:
        return [(f"m{i}", p) for i, p in enumerate(LLM_DIRS)]
    cands = []
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "config.json" not in files:
            continue
        if any(x in _norm(root) for x in LLM_EXCLUDE):
            continue
        w = [f for f in files if f.endswith((".safetensors", ".bin"))]
        if not w or not any(f.startswith("tokenizer") for f in files):
            continue
        size = sum(os.path.getsize(os.path.join(root, f)) for f in w) / 1e9
        if size <= LLM_HARD_GB:
            cands.append((root, size))
    chosen, seen = [], set()
    for hint in LLM_HINTS:
        h = _norm(hint)
        m = [c for c in cands if h in _norm(c[0])]
        if not m:
            continue
        ok = [c for c in m if c[1] <= LLM_MAX_GB]
        root, size = max(ok, key=lambda c: c[1]) if ok else min(m, key=lambda c: c[1])
        if root in seen:
            continue
        seen.add(root)
        chosen.append((hint, root))
        print(f"  LLM '{hint}': {root} ({size:.2f} GB)")
    if not chosen:
        raise FileNotFoundError(f"no LLM matching {LLM_HINTS} found under {INPUT_ROOT} "
                                f"(attach one via Add Input -> Models, Transformers framework)")
    return chosen


def llm_features(texts, path):
    """Mean-pooled mid-layer hidden states (N x 2H) and 12 perplexity-style statistics (N x 12)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not LLM_ALLOW_CPU:
        raise RuntimeError("no GPU: turn on a GPU accelerator in the notebook settings to use the LLM features")
    tick(f"LLM: {path} | device: {dev} | texts: {len(texts)}")
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    order = np.argsort([len(t) for t in texts], kind="stable")
    N = len(texts)

    def run_batch(model, idx, layers):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=LLM_MAXLEN).to(dev)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
            mask = enc["attention_mask"]
            m = mask.unsqueeze(-1).float()
            den = m.sum(1).clamp(min=1.0)
            pooled = torch.cat([(out.hidden_states[l].float() * m).sum(1) / den for l in layers],
                               dim=1).cpu().numpy()
            pp = np.zeros((len(idx), 12), np.float32)
            for j in range(len(idx)):
                Lj = int(mask[j].sum().item())
                if Lj < 3:
                    continue
                lsm = torch.log_softmax(out.logits[j, :Lj - 1].float(), dim=-1)
                tgt = enc["input_ids"][j, 1:Lj]
                lp = lsm.gather(1, tgt[:, None]).squeeze(1)
                ent = -(lsm.exp() * lsm).sum(-1)
                top5 = lsm.topk(5, dim=-1).indices
                t1 = (top5[:, 0] == tgt).float().mean().item()
                t5 = (top5 == tgt[:, None]).any(1).float().mean().item()
                a = lp.cpu().numpy()
                pp[j] = [a.mean(), a.std(), np.percentile(a, 5), np.percentile(a, 25), np.median(a),
                         np.percentile(a, 75), ent.mean().item(), ent.std().item(), t1, t5,
                         (lp + ent).mean().item(), np.log(Lj)]
        return pooled, pp

    dtypes = [torch.float16, torch.float32] if dev == "cuda" else [torch.float32]
    model = None
    for dt in dtypes:
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=dt)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dt)
        model = model.to(dev).eval()
        cfg = getattr(model.config, "text_config", model.config)
        nl = cfg.num_hidden_layers
        layers = sorted(set(max(1, int(nl * f)) for f in LLM_LAYERS))
        pooled, pp = run_batch(model, order[-LLM_BATCH:], layers)       # longest texts: worst case for overflow
        if np.isfinite(pooled).all() and np.isfinite(pp).all():
            tick(f"LLM loaded in {dt} | layers pooled: {layers} of {nl}")
            break
        tick(f"non-finite activations in {dt}; retrying in higher precision")
        del model
        model = None
        if dev == "cuda":
            torch.cuda.empty_cache()
    if model is None:
        raise RuntimeError("non-finite activations in every precision")

    H, PP = None, np.zeros((N, 12), np.float32)
    for b, start in enumerate(range(0, N, LLM_BATCH)):
        idx = order[start:start + LLM_BATCH]
        try:
            pooled, pp = run_batch(model, idx, layers)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            parts = [run_batch(model, [i], layers) for i in idx]
            pooled = np.vstack([p[0] for p in parts])
            pp = np.vstack([p[1] for p in parts])
        if H is None:
            H = np.zeros((N, pooled.shape[1]), np.float32)
        H[idx], PP[idx] = pooled, pp
        if b % 25 == 0:
            tick(f"LLM features: {min(start + LLM_BATCH, N)}/{N}")
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return np.nan_to_num(H), np.nan_to_num(PP)


def try_llms(texts):
    """[(label, H, PP), ...] for every LLM that could be used; failures are skipped."""
    if not USE_LLM:
        return []
    try:
        dirs = find_llm_dirs()
    except Exception:
        traceback.print_exc()
        tick("no LLM found -> continuing without LLM features")
        return []
    out = []
    for label, path in dirs:
        try:
            H, PP = llm_features(list(texts), path)
            out.append((label, H, PP))
        except Exception:
            traceback.print_exc()
            tick(f"LLM '{label}' unavailable -> skipped")
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    return out


# ---------------------------------------------------------------- locate inputs
bundle_path = find_file(BUNDLE_NAME)
MODE = "predict" if bundle_path else "train"
test_path = find_file("test.csv", [f"{INPUT_ROOT}/competitions/name-that-llm/test.csv"])
if test_path is None:
    print("test.csv not found. Contents of the input folder:")
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        print("  ", root, files[:10])
    raise FileNotFoundError("test.csv not found")
test = pd.read_csv(test_path)
test_texts = test["text"].astype(str).values

sub_path = find_file("sample_submission.parquet", [f"{INPUT_ROOT}/competitions/name-that-llm/sample_submission.parquet"])
try:
    sub = pd.read_parquet(sub_path)
except Exception:
    traceback.print_exc()
    sub = pd.DataFrame({"id": test["id"].values[:1], "model": ["gpt-5.5"]})  # only column names are used
ID_COL, LABEL_COL = sub.columns[0], sub.columns[1]
tick(f"MODE: {MODE} | bundle: {bundle_path} | test: {test_path} ({len(test)} rows)")

state = {}

# ================================================================ TRAIN mode
if MODE == "train":
    train_path = find_file("train.csv", [f"{INPUT_ROOT}/competitions/name-that-llm/train.csv"])
    if train_path is None:
        print("train.csv not found and no bundle attached. Contents of the input folder:")
        for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
            print("  ", root, files[:10])
        raise FileNotFoundError("Need train.csv (to train) or the bundle (to predict).")
    train = pd.read_csv(train_path)
    n = len(train)
    texts = train["text"].astype(str).values
    classes = np.array(sorted(train["model"].unique()))
    K = len(classes)
    y = np.searchsorted(classes, train["model"].values)
    tick(f"train rows: {n} | classes: {K}")

    llms = try_llms(np.concatenate([texts, test_texts]))   # train + test in one pass per LLM
    LABELS = [lb for lb, _, _ in llms]
    MODEL_FEATS = model_feats(LABELS)
    NAMES = list(MODEL_FEATS)

    feats = build_features(texts, state, fit=True)
    for lb, H, PP in llms:
        attach_llm(feats, lb, H[:n], PP[:n])
    tick("features: " + ", ".join(f"{k}={v.shape}" for k, v in feats.items()))

    FINAL, meta = "A", None
    if RUN_CV:
        oof = {nm: np.zeros((n, K)) for nm in NAMES}
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (tr, va) in enumerate(skf.split(np.zeros(n), y, groups=train["prompt_id"])):
            msg = []
            for nm in NAMES:
                X = feats[MODEL_FEATS[nm]]
                m = new_model(nm).fit(X[tr], y[tr])
                oof[nm][va] = logp(m, X[va])
                msg.append(f"{nm}={balanced_accuracy_score(y[va], oof[nm][va].argmax(1)):.3f}")
            tick(f"fold {f}: " + " ".join(msg))
        scores = {nm: balanced_accuracy_score(y, oof[nm].argmax(1)) for nm in NAMES}
        tick("CV balanced acc per model: " + " ".join(f"{k}={v:.4f}" for k, v in scores.items()))
        best_single = max(scores, key=scores.get)

        P = np.hstack([oof[nm] for nm in NAMES])
        best = (-1.0, None)
        for Cm in [0.03, 0.1]:
            oof_meta = np.zeros((n, K))
            skf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
            for tr2, va2 in skf2.split(P, y, groups=train["prompt_id"]):
                m2 = LogisticRegression(C=Cm, max_iter=1000).fit(P[tr2], y[tr2])
                oof_meta[va2] = m2.predict_log_proba(P[va2])
            acc = balanced_accuracy_score(y, oof_meta.argmax(1))
            tick(f"CV stack ({len(NAMES)} models), meta C={Cm}: {acc:.4f}")
            if acc > best[0]:
                best = (acc, Cm)
        if best[0] > scores[best_single]:
            FINAL = "stack"
            meta = LogisticRegression(C=best[1], max_iter=1000).fit(P, y)
        else:
            FINAL = best_single
        tick(f"best stack {best[0]:.4f} vs best single {best_single} {scores[best_single]:.4f} -> FINAL={FINAL}")

    fit_names = NAMES if FINAL == "stack" else [FINAL]
    models = {nm: new_model(nm).fit(feats[MODEL_FEATS[nm]], y) for nm in fit_names}
    tick(f"final models fitted: {fit_names}")

    if SAVE_BUNDLE:
        os.makedirs(OUT_DIR, exist_ok=True)
        joblib.dump(dict(state=state, models=models, classes=classes, FINAL=FINAL, meta=meta, NAMES=NAMES,
                         MODEL_FEATS=MODEL_FEATS, LABELS=LABELS, HEAD_TAIL=HEAD_TAIL, HT_W=HT_W),
                    f"{OUT_DIR}/{BUNDLE_NAME}", compress=3)
        tick("bundle saved")
    llm_te = {lb: (H[n:], PP[n:]) for lb, H, PP in llms}

# ================================================================ PREDICT mode
else:
    b = joblib.load(bundle_path)
    state, models, classes = b["state"], b["models"], b["classes"]
    FINAL, meta, NAMES, MODEL_FEATS = b["FINAL"], b["meta"], b["NAMES"], b["MODEL_FEATS"]
    LABELS, HEAD_TAIL, HT_W = b["LABELS"], b["HEAD_TAIL"], b["HT_W"]
    tick(f"loaded bundle | classes: {len(classes)} | FINAL: {FINAL} | LLMs: {LABELS}")
    llm_te = {}
    need = [lb for lb in LABELS if FINAL == "stack" or FINAL.endswith("_" + lb)]
    if need:
        dirs = dict(find_llm_dirs())
        for lb in need:                                      # required by the saved models
            llm_te[lb] = llm_features(list(test_texts), dirs[lb])

# ---------------------------------------------------------------- predict on test
Fte = build_features(test_texts, state, fit=False)
for lb, (H, PP) in llm_te.items():
    attach_llm(Fte, lb, H, PP)
LP = {nm: logp(models[nm], Fte[MODEL_FEATS[nm]]) for nm in models}
if FINAL == "stack":
    lp = meta.predict_log_proba(np.hstack([LP[nm] for nm in NAMES]))
else:
    lp = LP[FINAL]
pred = classes[lp.argmax(1)]

os.makedirs(OUT_DIR, exist_ok=True)
out = pd.DataFrame({ID_COL: test["id"].values, LABEL_COL: pred})
out.to_csv(f"{OUT_DIR}/submission.csv", index=False)
out.to_parquet(f"{OUT_DIR}/submission.parquet", index=False)  # in case parquet is required
tick(f"FINAL: {FINAL} | wrote {len(out)} predictions")
print(out.head(), out[LABEL_COL].value_counts().head(20), sep="\n")
