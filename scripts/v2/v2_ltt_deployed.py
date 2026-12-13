#!/usr/bin/env python3
"""v2f LTT WITH THE DEPLOYED MODEL (motivation: thresholds were calibrated on out-of-fold scores of the CV fold models but
applied to scores of the final refitted model, which breaks the exchangeability premise of Learn-then-Test).

A. Validity on train+dev, R repetitions. Responses are split 50/25/25 into FIT, CAL and HOLD.
   A1 "deployed": one LightGBM (fixed hyperparameters) is fitted on FIT; CAL and HOLD are scored by THAT model; thresholds are
      chosen on CAL and evaluated on HOLD. Exchangeability holds by construction.
   A2 "transfer" (the paper's procedure in miniature): thresholds are chosen on 5-fold grouped OOF scores within FIT, then applied
      to HOLD scored by the model refitted on all of FIT.
   Recorded per method and alpha: share of repetitions in which the realised FP share on HOLD exceeds alpha, mean coverage,
   mean realised FP share, share of repetitions that display nothing.
B. Test set with deployed calibration: for 10 seeds, fit on 70% of train+dev responses, calibrate on the other 30% scored by the
   same model, apply to the test set once per seed (grouped bootstrap CI for seed 0).
C. Margin-adjusted empirical thresholds on the paper's own resplits (1,000 response-level 50/50 resplits of the stored OOF scores):
   empirical rule at target alpha - m; reports the smallest margin m whose exceedance is <= 0.10 and the coverage it keeps,
   next to LTT-CLT (Bonferroni) and LTT-CLT with fixed-sequence testing on the same resplits.
Methods: empirical, ltt_clt (Bonferroni over K), ltt_clt_fs (fixed-sequence from the strictest threshold).
Systems: B1 and POOL (POOL needs 12_v2_experiments/pool_baselines/_local_matrices from v2_pool_baselines.py).
No existing file is modified. Outputs (numbers only): 12_v2_experiments/ltt_deployed/.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold
from v2_common import C, SYSTEMS, OUT, SEED_V2, Frozen, nref_by_group, pc, f05, log

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=100); ap.add_argument("--seeds_B", type=int, default=10)
ap.add_argument("--n_split", type=int, default=1000); ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--K", type=int, default=50); ap.add_argument("--systems", default="B1,POOL"); ap.add_argument("--tag", default="ltt_deployed")
a = ap.parse_args()
ALPHAS = [0.25, 0.30, 0.35]; DELTA = 0.10; METHODS = ["empirical", "ltt_clt", "ltt_clt_fs"]
OD = f"{OUT}/{a.tag}"; os.makedirs(OD, exist_ok=True); T0 = time.time()
LOC = f"{OUT}/pool_baselines/_local_matrices"


def conflicts_keep(df, score):   # identical to v2 stage 1
    keep = np.zeros(len(df), bool)
    o_s, o_e, u = df["o_start"].values, df["o_end"].values, df["utt_id"].values
    order = np.lexsort((np.random.RandomState(C.SEED).permutation(len(df)), score))
    kept = {}
    for i in order:
        s, e = o_s[i], o_e[i]; ok = True
        for s2, e2 in kept.get(u[i], []):
            if s == e or s2 == e2:
                p, (q1, q2) = (s, (s2, e2)) if s == e else (s2, (s, e))
                clash = (q1 == q2 == p) or (q1 < p < q2)
            else:
                clash = max(s, s2) < min(e, e2)
            if clash:
                ok = False; break
        if ok:
            keep[i] = True; kept.setdefault(u[i], []).append((s, e))
    return keep


def grid_from(s, K):
    return np.unique(np.quantile(s, np.linspace(1.0 / K, 1.0, K)))


def mats(groups, y, s, grid, glist):
    gi = pd.Index(glist).get_indexer(groups); assert (gi >= 0).all()
    k0 = np.searchsorted(grid, s, side="left"); G, K = len(glist), len(grid)
    n = np.zeros((G, K + 1)); fp = np.zeros((G, K + 1))
    np.add.at(n, (gi, k0), 1); np.add.at(fp, (gi, k0), y)
    return np.cumsum(n, 1)[:, :K], np.cumsum(fp, 1)[:, :K], np.bincount(gi, minlength=G).astype(float)


def clt_p(n, fp, alpha):
    Z = fp - alpha * n; G = len(Z); mu = Z.mean(0); sd = Z.std(0, ddof=1) if G > 1 else np.zeros(Z.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, mu / (sd / np.sqrt(G)), np.where(mu < 0, -np.inf, np.inf))
    return norm.cdf(z)


def choose(n, fp, alpha, K, emp_target=None):
    N = n.sum(0); F = fp.sum(0); t = alpha if emp_target is None else emp_target
    ok = (N > 0) & (F <= t * N)
    out = {"empirical": int(np.max(np.where(ok)[0])) if ok.any() else -1}
    if emp_target is not None:
        return out
    p = clt_p(n, fp, alpha)
    rej = p <= DELTA / K; out["ltt_clt"] = int(np.max(np.where(rej)[0])) if rej.any() else -1
    k = -1
    for j in range(len(p)):              # fixed sequence: strictest threshold first, stop at the first non-rejection
        if p[j] <= DELTA:
            k = j
        else:
            break
    out["ltt_clt_fs"] = k
    return out


def thr_of(grid, k):
    return grid[k] if k >= 0 else -np.inf


def realised(df_, s_, t):
    m = s_ <= t; n_ = int(m.sum()); f_ = int((m & (df_["false_feedback"].values == 1)).sum())
    return n_, (f_ / n_ if n_ else np.nan), n_ / max(len(df_), 1)


# ---------------------------------------------------------------- data
def load(sysname):
    if sysname == "B1":
        cfg = SYSTEMS["B1"]; fr = Frozen(cfg["art"]); cols = fr.cols
        d, nref = C.load()
        e = pd.read_csv(f"{cfg['ev']}/features_eval.csv"); nrefE = nref_by_group(cfg["ev"], ["eval"])
        return d, nref, e, nrefE, cols, False
    d = pd.read_pickle(f"{LOC}/pool_trdev.pkl"); e = pd.read_pickle(f"{LOC}/pool_eval.pkl")
    nref = pd.read_pickle(f"{LOC}/nref_trdev.pkl"); nrefE = pd.read_pickle(f"{LOC}/nref_eval.pkl")
    cols = json.load(open(f"{LOC}/pool_cols.json"))["FULL"]
    return d, nref, e, nrefE, cols, True


def prep(df_, s_, conf):
    if not conf:
        return df_.reset_index(drop=True), s_
    k = conflicts_keep(df_, s_); return df_[k].reset_index(drop=True), s_[k]


rowsA, rowsB, rowsC, info = [], [], [], {}
for sysname in a.systems.split(","):
    ts = time.time()
    d, nref, e, nrefE, cols, conf = load(sysname)
    p_fix, inner = C.tune("lgbm", cols, d)
    info[sysname] = dict(n_trdev=len(d), n_eval=len(e), params=p_fix, inner_auc=inner, conflicts=conf)
    resp = np.array(sorted(set(nref.index) | set(d["group"])))
    gidx = {g: i for i, g in enumerate(resp)}; rg = d["group"].map(gidx).values
    log(sysname, "tuned", p_fix, f"({time.time() - T0:.0f}s)")
    # ---------------- A
    for r in range(a.reps):
        rng = np.random.RandomState(SEED_V2 + 7 * r); perm = rng.permutation(len(resp)); nR = len(resp)
        FIT, CAL, HOLD = perm[: nR // 2], perm[nR // 2: 3 * nR // 4], perm[3 * nR // 4:]
        inF, inC, inH = np.isin(rg, FIT), np.isin(rg, CAL), np.isin(rg, HOLD)
        dF, dC, dH = d[inF].reset_index(drop=True), d[inC].reset_index(drop=True), d[inH].reset_index(drop=True)
        sCH, _ = C.lgb_fit_predict(dF[cols], dF["false_feedback"], pd.concat([dC[cols], dH[cols]]), p_fix)
        sC, sH = sCH[: len(dC)], sCH[len(dC):]
        dCk, sCk = prep(dC, sC, conf); dHk, sHk = prep(dH, sH, conf)
        # A2: OOF within FIT
        oof = np.zeros(len(dF))
        for tr_, te_ in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED_V2 + r).split(dF, dF["false_feedback"], dF["group"]):
            oof[te_] = C.lgb_fit_predict(dF.iloc[tr_][cols], dF.iloc[tr_]["false_feedback"], dF.iloc[te_][cols], p_fix)[0]
        dFk, sFk = prep(dF, oof, conf)
        for variant, (dcal, scal, gl) in {"A1_deployed": (dCk, sCk, resp[CAL]), "A2_transfer": (dFk, sFk, resp[FIT])}.items():
            grid = grid_from(scal, a.K); K = len(grid)
            n, fp, m = mats(dcal["group"].values, dcal["false_feedback"].values.astype(float), scal, grid, gl)
            for alpha in ALPHAS:
                ch = choose(n, fp, alpha, K)
                for meth in METHODS:
                    nn, sh, cov = realised(dHk, sHk, thr_of(grid, ch[meth]))
                    rowsA.append(dict(system=sysname, variant=variant, rep=r, alpha=alpha, method=meth, shown=nn, fp_share=sh,
                                      coverage=cov, exceed=bool(nn and sh > alpha), nothing=nn == 0))
        if r % 10 == 0:
            el = time.time() - ts; log(f"{sysname} A rep {r}/{a.reps} ({el:.0f}s; about {el / (r + 1) * (a.reps - r - 1) / 60:.1f} min left for A)")
    # ---------------- B
    nE = int(nrefE.sum()); gE = np.array(sorted(set(nrefE.index) | set(e["group"])))
    for sd_ in range(a.seeds_B):
        rng = np.random.RandomState(SEED_V2 + 1000 + sd_); perm = rng.permutation(len(resp)); cut = int(round(0.7 * len(resp)))
        FIT, CAL = perm[:cut], perm[cut:]
        inF, inC = np.isin(rg, FIT), np.isin(rg, CAL)
        dF, dC = d[inF].reset_index(drop=True), d[inC].reset_index(drop=True)
        sCE, _ = C.lgb_fit_predict(dF[cols], dF["false_feedback"], pd.concat([dC[cols], e[cols]]), p_fix)
        dCk, sCk = prep(dC, sCE[: len(dC)], conf); eK, sEK = prep(e, sCE[len(dC):], conf)
        grid = grid_from(sCk, a.K); K = len(grid)
        n, fp, m = mats(dCk["group"].values, dCk["false_feedback"].values.astype(float), sCk, grid, resp[CAL])
        yE = eK["false_feedback"].values
        for alpha in ALPHAS:
            ch = choose(n, fp, alpha, K)
            for meth in METHODS:
                t = thr_of(grid, ch[meth]); msk = sEK <= t; nn = int(msk.sum()); ff = int((msk & (yE == 1)).sum())
                tp = int(eK.loc[msk & (yE == 0), ["utt_id", "matched_ref_idx"]].drop_duplicates().shape[0]) if "matched_ref_idx" in eK and conf else nn - ff
                P_ = tp / nn if nn else np.nan; R_ = tp / nE
                row = dict(system=sysname, seed=sd_, alpha=alpha, method=meth, shown=nn, coverage=nn / len(eK),
                           fp_share=(ff / nn if nn else np.nan), recall=R_, F05=f05(P_, R_) if nn else 0.0)
                if sd_ == 0:
                    gi = {g: np.where(eK["group"].values == g)[0] for g in gE}; rb = np.random.RandomState(SEED_V2); bs = []
                    for _ in range(a.n_boot):
                        idx = np.concatenate([gi[g] for g in rb.choice(gE, len(gE), replace=True)])
                        k_ = msk[idx].sum(); bs.append((msk[idx] & (yE[idx] == 1)).sum() / k_ if k_ else np.nan)
                    row["fp_share_ci95"] = json.dumps([round(x, 4) if x is not None else None for x in pc(bs)])
                rowsB.append(row)
    log(sysname, "B done", f"({time.time() - T0:.0f}s)")
    info[sysname]["seconds"] = round(time.time() - ts, 1)

# ---------------- C: margin-adjusted empirical thresholds on the paper's own resplits of stored OOF scores
for sysname in a.systems.split(","):
    if sysname == "B1":
        oof = pd.read_csv(SYSTEMS["B1"]["oof"]); nref = nref_by_group(SYSTEMS["B1"]["td"], ["train", "dev"]); s = oof["s_risk_lgbm"].values
    else:
        oof = pd.read_csv(f"{OUT}/stage1_v3/oof_pool_kept.csv"); nref = pd.read_pickle(f"{LOC}/nref_trdev.pkl"); s = oof["s_risk_lgbm"].values
    y = oof["false_feedback"].values.astype(float); g = oof["group"].values
    gl = np.array(sorted(set(g) | set(nref.index))); grid = grid_from(s, a.K); K = len(grid)
    n, fp, m = mats(g, y, s, grid, gl)
    MARG = np.round(np.arange(0.0, 0.151, 0.01), 2)
    for alpha in ALPHAS:
        rng = np.random.RandomState(SEED_V2 + int(alpha * 100))
        acc = {}
        for _ in range(a.n_split):
            perm = rng.permutation(len(gl)); cal, ev = perm[: len(gl) // 2], perm[len(gl) // 2:]
            ch = choose(n[cal], fp[cal], alpha, K)
            picks = {meth: ch[meth] for meth in ["ltt_clt", "ltt_clt_fs"]}
            for mg in MARG:
                picks[f"empirical_m{mg:.2f}"] = choose(n[cal], fp[cal], alpha, K, emp_target=alpha - mg)["empirical"]
            for meth, k in picks.items():
                N_ = n[ev, k].sum() if k >= 0 else 0.0; F_ = fp[ev, k].sum() if k >= 0 else 0.0
                A_ = acc.setdefault(meth, dict(ex=0, cov=[], none=0))
                A_["ex"] += int(N_ > 0 and F_ / N_ > alpha); A_["cov"].append(N_ / m[ev].sum()); A_["none"] += int(N_ == 0)
        for meth, A_ in acc.items():
            rowsC.append(dict(system=sysname, alpha=alpha, method=meth, exceed_rate=A_["ex"] / a.n_split,
                              mean_coverage=float(np.mean(A_["cov"])), share_nothing=A_["none"] / a.n_split))
    log(sysname, "C done", f"({time.time() - T0:.0f}s)")

A = pd.DataFrame(rowsA); B = pd.DataFrame(rowsB); Cc = pd.DataFrame(rowsC)
A.to_csv(f"{OD}/A_validity_reps.csv", index=False); B.to_csv(f"{OD}/B_test_deployed.csv", index=False); Cc.to_csv(f"{OD}/C_margin_resplits.csv", index=False)
json.dump(dict(info=info, alphas=ALPHAS, delta=DELTA, K=a.K, reps=a.reps, seeds_B=a.seeds_B, n_split=a.n_split, seed=SEED_V2,
               total_seconds=round(time.time() - T0, 1)), open(f"{OD}/run_info.json", "w"), indent=1, default=str)
L = ["# v2f LTT with the deployed model (auto-generated; numbers only)", ""]
L += ["## A. Validity on train+dev (FIT 50% / CAL 25% / HOLD 25%)", ""]
agg = A.groupby(["system", "variant", "method", "alpha"]).agg(exceed=("exceed", "mean"), coverage=("coverage", "mean"),
                                                             fp_share=("fp_share", "mean"), nothing=("nothing", "mean")).round(3)
L.append(agg.to_string()); L.append("")
L += ["## B. Test set, calibration on 30% of train+dev scored by the deployed model (10 seeds)", ""]
aggB = B.groupby(["system", "method", "alpha"]).agg(fp_mean=("fp_share", "mean"), fp_min=("fp_share", "min"), fp_max=("fp_share", "max"),
                                                    cov=("coverage", "mean"), recall=("recall", "mean"), F05=("F05", "mean")).round(4)
L.append(aggB.to_string()); L.append("")
L.append("Seed 0 rows with test FP-share CI:"); L.append(B[B.seed == 0].round(4).to_string(index=False)); L.append("")
L += ["## C. Margin-adjusted empirical thresholds vs LTT-CLT on 1,000 resplits of stored OOF scores", ""]
for (sy, al), sub in Cc.groupby(["system", "alpha"]):
    emp = sub[sub.method.str.startswith("empirical")].copy(); emp["m"] = emp.method.str[-4:].astype(float)
    ok = emp[emp.exceed_rate <= 0.10].sort_values("m")
    best = ok.iloc[0] if len(ok) else None
    lt = sub.set_index("method")
    L.append(f"- {sy} alpha={al}: LTT-CLT exceed={lt.loc['ltt_clt', 'exceed_rate']:.3f} cov={lt.loc['ltt_clt', 'mean_coverage']:.3f}; "
             f"fixed-seq exceed={lt.loc['ltt_clt_fs', 'exceed_rate']:.3f} cov={lt.loc['ltt_clt_fs', 'mean_coverage']:.3f}; "
             + (f"smallest margin with exceed<=0.10: m={best.m:.2f} exceed={best.exceed_rate:.3f} cov={best.mean_coverage:.3f}" if best is not None else "no margin <= 0.15 reached exceed<=0.10"))
L.append(""); L.append(Cc.round(3).to_string(index=False))
open(f"{OD}/SUMMARY_ltt_deployed.md", "w").write("\n".join(L) + "\n")
log("LTT DEPLOYED DONE", round(time.time() - T0, 1), "s ->", OD)
