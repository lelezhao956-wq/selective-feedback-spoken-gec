"""Shared helpers for the v2 experiments (spoken GEC selective feedback).
Read-only with respect to all existing files: everything new is written under $EXP_DIR/12_v2_experiments/.
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd

EXP = os.environ.get("EXP_DIR") or sys.exit("EXP_DIR is not set")
SCRIPTS = os.environ.get("ORIG_SCRIPTS") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPTS)
import c_model as C  # noqa: E402  (original, unchanged)
import lightgbm as lgb  # noqa: E402

R = f"{EXP}/05_runs"
OUT = f"{EXP}/12_v2_experiments"
CORPUS = os.environ.get("CORPUS_DIR") or f"{EXP}/sandi-corpus-2025-2"
SEED_V2 = 20261125

SYSTEMS = {
    "B1": dict(oof=f"{R}/2026-11-10_C2_cv/oof_scores.csv", art=f"{R}/2026-11-10_C6_final",
               td=f"{R}/2026-11-10_C1_features", ev=f"{R}/2026-11-10_C7_B1_eval/features",
               stored=f"{EXP}/06_results/eval_results.json"),
    "W": dict(oof=f"{R}/2026-11-10_D_W_model/05_runs/2026-11-10_C2_cv/oof_scores.csv",
              art=f"{R}/2026-11-10_D_W_model/05_runs/2026-11-10_C6_final",
              td=f"{R}/2026-11-10_D_W_model/features", ev=f"{R}/2026-11-10_D_W_eval/features",
              stored=f"{EXP}/06_results/D_W_eval_retrained.json"),
    "Q": dict(oof=f"{R}/2026-11-10_D_Q_model/05_runs/2026-11-10_C2_cv/oof_scores.csv",
              art=f"{R}/2026-11-10_D_Q_model/05_runs/2026-11-10_C6_final",
              td=f"{R}/2026-11-10_D_Q_model/features", ev=f"{R}/2026-11-10_D_Q_eval/features",
              stored=f"{EXP}/06_results/D_Q_eval_retrained.json"),
}


def log(*a):
    print(*a, flush=True)


def nref_by_group(feat_dir, splits):
    u = pd.concat([pd.read_csv(f"{feat_dir}/utt_counts_{ds}.csv") for ds in splits], ignore_index=True)
    return u.groupby("group")["n_ref_edits"].sum()


class Frozen:
    """Frozen stage-C/D artifacts (risk_lgbm.txt + gec_lr.pkl), used exactly as in c7_eval.py / e_explore.py."""

    def __init__(self, art):
        self.fit = json.load(open(f"{art}/final_fit.json"))
        self.cols = self.fit["feature_columns"]
        self.cat = self.fit["models"]["risk_lgbm"]["categories"]
        self.boost = lgb.Booster(model_file=f"{art}/risk_lgbm.txt")
        self.gec = pickle.load(open(f"{art}/gec_lr.pkl", "rb"))

    def score(self, df):
        X = df[self.cols].copy()
        for c, lev in self.cat.items():
            X[c] = X[c].astype(str).astype(pd.CategoricalDtype(lev))
        return {"risk_lgbm": self.boost.predict(X), "gec_lr": self.gec.predict_proba(df[C.GROUPS["GEC"]])[:, 1]}


def sla_marks():
    m = {}
    for ds in ["train", "dev", "eval"]:
        p = f"{CORPUS}/reference-materials/sla-marks/{ds}-sla-overall.tsv"
        t = pd.read_csv(p, sep="\t", header=None, names=["g", "s"])
        m.update(dict(zip(t.g, t.s)))
    return m


def band(s):
    s = np.asarray(s, float)
    return np.where(np.isnan(s), "NO_MARK", np.where(s < 3.5, "LOW", np.where(s < 4.5, "MID", "HIGH")))


def pc(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def pv(diff):
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else None


def f05(P, R):
    return 1.25 * P * R / (0.25 * P + R) if (P + R) > 0 else 0.0


def wsr_pvalue(X, alpha, delta_eff, c=0.5, seed=SEED_V2):
    """Finite-sample p-value for H0: E[X] > alpha, X in [0,1] i.i.d. over calibration units (rows of X; columns = thresholds).
    Betting test (Waudby-Smith & Ramdas, 2024, predictable plug-in bets): capital K_t = prod(1 + lam_t (alpha - X_t)),
    a nonnegative supermartingale under H0; p = 1 / max_t K_t (Ville). lam_t in [0, c/(1-alpha)] keeps capital positive."""
    X = np.asarray(X, float)[np.random.RandomState(seed).permutation(len(X))]
    G, K = X.shape
    logK = np.zeros(K); best = np.zeros(K)
    s1 = np.zeros(K); s2 = np.zeros(K)
    for t in range(G):
        mu_prev = (0.5 + s1) / (t + 1)
        sig2_prev = (0.25 + s2) / (t + 1)
        lam = np.minimum(np.sqrt(2 * np.log(1 / delta_eff) / (G * sig2_prev)), c / (1 - alpha))
        x = X[t]
        logK += np.log1p(lam * (alpha - x))
        best = np.maximum(best, logK)
        mu_t = (0.5 + s1 + x) / (t + 2)
        s1 += x; s2 += (x - mu_t) ** 2
        del mu_prev
    return np.minimum(1.0, np.exp(-best))


def ltt_pvals(n, fp, m, alpha, delta_eff):
    """n, fp: (G,K) shown / shown-FP counts per calibration group and threshold; m: (G,) candidates per group.
    Z_g = FP_g - alpha*n_g; H0: E[Z] > 0. CLT z-test (asymptotic) and WSR on X_g = (Z_g + alpha*M)/M in [0,1], M = max m_g
    (E[Z] <= 0  <=>  E[X] <= alpha)."""
    from scipy.stats import norm
    Z = fp - alpha * n; G = len(Z)
    mu = Z.mean(0); sd = Z.std(0, ddof=1) if G > 1 else np.zeros(Z.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, mu / (sd / np.sqrt(G)), np.where(mu < 0, -np.inf, np.inf))
    M = float(m.max()) if len(m) else 1.0
    X = np.clip((Z + alpha * M) / M, 0, 1)
    return {"ltt_clt": norm.cdf(z), "ltt_wsr": wsr_pvalue(X, alpha, delta_eff)}
