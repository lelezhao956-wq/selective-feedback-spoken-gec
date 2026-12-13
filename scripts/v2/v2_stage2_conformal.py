#!/usr/bin/env python3
"""v2 STAGE 2: risk-controlled selective feedback with finite-sample guarantees (Learn-then-Test, Angelopoulos et al.).

Target: the false-feedback (FP) share among DISPLAYED edits, defined as the ratio of expectations E[#FP shown]/E[#shown]
over learner responses (test-response groups), which is <= alpha iff E[Z] <= 0 with Z_g(t) = FP_g(t) - alpha * n_g(t).
For each threshold t on a label-free grid (K quantiles of the calibration scores) we test H0_t: E[Z(t)] > 0 with
  - LTT-Hoeffding: finite-sample p-value, Z_g in [-alpha*m_g, (1-alpha)*m_g] (m_g = candidates in group g)
  - LTT-CLT:       one-sided z-test (asymptotic)
and select the largest t whose H0 is rejected under Bonferroni over the K thresholds (family-wise error delta).
Comparison: EMPIRICAL = the paper's rule (largest t whose pooled calibration FP share <= alpha).
MONDRIAN: the same procedure separately within proficiency bands (LOW/MID/HIGH by sla-marks; NO_MARK -> global threshold).

Calibration set = stored train+dev OOF scores (group = test response). Test = eval edits scored ONCE with the frozen
artifacts (checked against the stored eval JSON). Validity = 1,000 random 50/50 response-level resplits of train+dev OOF.
No existing file is modified. Outputs: $EXP_DIR/12_v2_experiments/stage2/.
Usage (sgec-c env): EXP_DIR=... python -I v2_stage2_conformal.py [--n_boot 1000] [--n_split 1000]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse, json, os, time
import numpy as np
import pandas as pd
from scipy.stats import norm
from v2_common import C, SYSTEMS, OUT, SEED_V2, Frozen, nref_by_group, sla_marks, band, pc, f05, log, ltt_pvals

ap = argparse.ArgumentParser()
ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--n_split", type=int, default=1000)
ap.add_argument("--systems", default="B1,W,Q,POOL"); ap.add_argument("--pool_dir", default="stage1_v3"); ap.add_argument("--tag", default="stage2"); ap.add_argument("--K", type=int, default=50)
a = ap.parse_args()
ALPHAS = [0.20, 0.25, 0.30, 0.35]; DELTA = 0.10; SCORES = ["risk_lgbm", "gec_lr"]; BANDS = ["LOW", "MID", "HIGH"]
OD = f"{OUT}/{a.tag}"; os.makedirs(OD, exist_ok=True)
T0 = time.time()
MARKS = sla_marks()


def grid_from(s, K):
    g = np.unique(np.quantile(s, np.linspace(1.0 / K, 1.0, K)))
    return g


def group_matrices(groups, y, s, grid, glist):
    """n[g,k], fp[g,k], tp[g,k]: edits of group g with score <= grid[k]; m[g] = all candidates of group g."""
    gi = pd.Index(glist).get_indexer(groups); assert (gi >= 0).all()
    k0 = np.searchsorted(grid, s, side="left")            # shown for all k >= k0
    G, K = len(glist), len(grid)
    n = np.zeros((G, K + 1)); fp = np.zeros((G, K + 1))
    np.add.at(n, (gi, k0), 1); np.add.at(fp, (gi, k0), y)
    n = np.cumsum(n, 1)[:, :K]; fp = np.cumsum(fp, 1)[:, :K]
    m = np.bincount(gi, minlength=G).astype(float)
    return n, fp, n - fp, m


def pvals(n, fp, m, alpha, rows):
    out = ltt_pvals(n[rows], fp[rows], m[rows], alpha, DELTA / n.shape[1])
    Z = fp[rows] - alpha * n[rows]; S = Z.sum(0); den = (m[rows] ** 2).sum()
    out["ltt_hoeff"] = np.where(S < 0, np.exp(-2 * S ** 2 / den), 1.0) if den > 0 else np.ones_like(S)
    return out


def choose(n, fp, m, alpha, rows, K):
    """Returns grid index (or -1 = show nothing) for every method, using calibration groups `rows`."""
    out = {}
    N = n[rows].sum(0); F = fp[rows].sum(0)
    ok = (N > 0) & (F <= alpha * N)
    out["empirical"] = int(np.max(np.where(ok)[0])) if ok.any() else -1
    for meth, p in pvals(n, fp, m, alpha, rows).items():
        rej = p <= DELTA / K
        out[meth] = int(np.max(np.where(rej)[0])) if rej.any() else -1
    return out


def realised(n, fp, tp, rows, k):
    if k < 0:
        return 0.0, np.nan, 0.0
    N = n[rows, k].sum(); F = fp[rows, k].sum()
    return N, (F / N if N else np.nan), tp[rows, k].sum()


test_rows, valid_rows, checks = [], [], {}
for sysname in a.systems.split(","):
    ts = time.time()
    if sysname == "POOL":   # B1+Q merged, conflict-resolved pool from stage 1 (same responses and references as B1)
        PD = f"{OUT}/{a.pool_dir}"; cfg = SYSTEMS["B1"]
        oof = pd.read_csv(f"{PD}/oof_pool_kept.csv")
        ev = pd.read_csv(f"{PD}/eval_pool_edits_kept.csv")
        nref_cal = nref_by_group(cfg["td"], ["train", "dev"]); nref_ev = nref_by_group(cfg["ev"], ["eval"]); N_EV = int(nref_ev.sum())
        SE = {"risk_lgbm": ev["score"].values}
        checks[sysname] = dict(eval_score_check="scores from stage-1 final pool model (fitted once, eval scored once)", ok=True,
                               n_oof=len(oof), n_eval=len(ev), N_ref_eval=N_EV)
        sys_scores = ["risk_lgbm"]
    else:
        cfg = SYSTEMS[sysname]
        oof = pd.read_csv(cfg["oof"])
        nref_cal = nref_by_group(cfg["td"], ["train", "dev"])
        ev = pd.read_csv(f"{cfg['ev']}/features_eval.csv")
        nref_ev = nref_by_group(cfg["ev"], ["eval"]); N_EV = int(nref_ev.sum())
        SE = Frozen(cfg["art"]).score(ev)
        # ---- check: recomputed eval scores reproduce the stored eval JSON
        st = json.load(open(cfg["stored"]))["point"]
        chk = {n: {k: [C.metrics(ev["false_feedback"].values, SE[n], N_EV)[k], st[n][k]] for k in ["AUROC", "AURC", "P@0.5"]} for n in SCORES}
        checks[sysname] = dict(eval_score_check=chk, ok=all(abs(v[0] - v[1]) < 1e-9 for n in chk for v in chk[n].values()),
                               n_oof=len(oof), n_eval=len(ev), N_ref_eval=N_EV)
        assert checks[sysname]["ok"], ("eval scores differ from stored eval JSON", sysname, chk)
        sys_scores = SCORES
    yO = oof["false_feedback"].values.astype(float); yE = ev["false_feedback"].values.astype(float)
    gO = oof["group"].values; gE = ev["group"].values
    glistO = np.array(sorted(set(gO) | set(nref_cal.index))); glistE = np.array(sorted(set(gE) | set(nref_ev.index)))
    bandO = band(pd.Series(glistO).map(MARKS).values); bandE_edge = band(pd.Series(gE).map(MARKS).values)
    checks[sysname]["bands_calibration_groups"] = {b: int((bandO == b).sum()) for b in BANDS + ["NO_MARK"]}
    for sc in sys_scores:
        sO = oof[f"s_{sc}"].values; sEv = SE[sc]
        grid = grid_from(sO, a.K); K = len(grid)
        nO, fpO, tpO, mO = group_matrices(gO, yO, sO, grid, glistO)
        allrows = np.arange(len(glistO))
        brows = {b: np.where(bandO == b)[0] for b in BANDS}
        for alpha in ALPHAS:
            # ---------------- thresholds from the full train+dev OOF -> test once
            ch = choose(nO, fpO, mO, alpha, allrows, K)
            chb = {b: choose(nO, fpO, mO, alpha, brows[b], K) for b in BANDS}
            thr = {meth: (grid[k] if k >= 0 else -np.inf) for meth, k in ch.items()}
            for meth in ["ltt_clt", "ltt_wsr", "ltt_hoeff"]:
                tb = {b: (grid[chb[b][meth]] if chb[b][meth] >= 0 else -np.inf) for b in BANDS}
                thr[f"mondrian_{meth}"] = tb
            for meth, t in thr.items():
                tvec = np.array([t.get(b, thr[meth.replace("mondrian_", "")]) for b in bandE_edge]) if isinstance(t, dict) else np.full(len(yE), t)
                sh = sEv <= tvec

                def stat(idx):
                    s_, y_ = sh[idx], yE[idx]; k = s_.sum(); f = (s_ & (y_ == 1)).sum(); tpn = k - f
                    return k, f, tpn
                k, f, tpn = stat(np.arange(len(yE)))
                P = 1 - f / k if k else np.nan; Rr = tpn / N_EV
                row = dict(system=sysname, score=sc, alpha=alpha, method=meth,
                           threshold=json.dumps({b: float(v) for b, v in t.items()}) if isinstance(t, dict) else float(t),
                           coverage=k / len(yE), n_shown=int(k), fp_share=(f / k if k else np.nan), precision=P, recall=Rr,
                           F05=f05(P, Rr) if k else 0.0, violates_alpha=bool(k and f / k > alpha))
                for b in BANDS:
                    mb = bandE_edge == b; kb = sh[mb].sum()
                    row[f"fp_share_{b}"] = float((sh[mb] & (yE[mb] == 1)).sum() / kb) if kb else np.nan
                    row[f"coverage_{b}"] = float(kb / mb.sum()) if mb.sum() else np.nan
                # grouped bootstrap on the test set
                gi = {g: np.where(gE == g)[0] for g in glistE}
                rng = np.random.RandomState(SEED_V2); BS = {"fp_share": [], "coverage": [], "recall": []}
                for _ in range(a.n_boot):
                    gs = rng.choice(glistE, len(glistE), replace=True)
                    idx = np.concatenate([gi[g] for g in gs]); nr = sum(nref_ev.get(g, 0) for g in gs)
                    kb, fb, tb_ = stat(idx)
                    BS["fp_share"].append(fb / kb if kb else np.nan); BS["coverage"].append(kb / len(idx) if len(idx) else np.nan)
                    BS["recall"].append(tb_ / nr if nr else np.nan)
                for kk, v in BS.items():
                    row[f"{kk}_ci95"] = json.dumps([round(x, 4) if x is not None else None for x in pc(v)])
                test_rows.append(row)
            # ---------------- validity: response-level resplits of train+dev OOF (calibrate on half, evaluate on the other half)
            rng = np.random.RandomState(SEED_V2 + int(alpha * 100))
            V = {m_: dict(viol=0, share=[], cov=[], none=0) for m_ in ["empirical", "ltt_clt", "ltt_wsr", "ltt_hoeff", "mondrian_ltt_clt", "mondrian_ltt_wsr"]}
            totO = nO[:, -1].sum()
            for _ in range(a.n_split):
                perm = rng.permutation(len(glistO)); cal, evh = perm[: len(perm) // 2], perm[len(perm) // 2:]
                chs = choose(nO, fpO, mO, alpha, cal, K)
                for meth in ["empirical", "ltt_clt", "ltt_wsr", "ltt_hoeff"]:
                    Nn, sh_, _ = realised(nO, fpO, tpO, evh, chs[meth])
                    V[meth]["none"] += int(chs[meth] < 0)
                    V[meth]["share"].append(sh_); V[meth]["cov"].append(Nn / mO[evh].sum())
                    V[meth]["viol"] += int(bool(Nn) and sh_ > alpha)
                chb_s = {}
                for b in BANDS:
                    cb = cal[bandO[cal] == b]
                    chb_s[b] = choose(nO, fpO, mO, alpha, cb, K) if len(cb) > 1 else None
                for meth in ["ltt_clt", "ltt_wsr"]:
                    Ntot, Ftot = 0.0, 0.0
                    for b in BANDS + ["NO_MARK"]:
                        eb = evh[bandO[evh] == b]
                        kb = chs[meth] if b == "NO_MARK" else (chb_s[b][meth] if chb_s[b] else -1)
                        if kb >= 0 and len(eb):
                            Ntot += nO[eb, kb].sum(); Ftot += fpO[eb, kb].sum()
                    key = f"mondrian_{meth}"; sh_ = Ftot / Ntot if Ntot else np.nan
                    V[key]["share"].append(sh_); V[key]["cov"].append(Ntot / mO[evh].sum()); V[key]["viol"] += int(Ntot > 0 and sh_ > alpha)
                    V[key]["none"] += int(Ntot == 0)
            for meth, v in V.items():
                valid_rows.append(dict(system=sysname, score=sc, alpha=alpha, method=meth, n_splits=a.n_split,
                                       violation_rate=v["viol"] / a.n_split, mean_fp_share=float(np.nanmean(v["share"])),
                                       mean_coverage=float(np.mean(v["cov"])), share_show_nothing=v["none"] / a.n_split))
            log(f"{sysname} {sc} alpha={alpha} done ({time.time() - T0:.0f}s)")
    checks[sysname]["seconds"] = round(time.time() - ts, 1)

T = pd.DataFrame(test_rows); Vd = pd.DataFrame(valid_rows)
T.to_csv(f"{OD}/test_results.csv", index=False); Vd.to_csv(f"{OD}/validity_resplits.csv", index=False)
json.dump(dict(checks=checks, alphas=ALPHAS, delta=DELTA, K=a.K, n_boot=a.n_boot, n_split=a.n_split, seed=SEED_V2,
               total_seconds=round(time.time() - T0, 1)), open(f"{OD}/run_info.json", "w"), indent=1, default=str)

# ---------------- compact summary (numbers only)
L = ["# Stage 2 summary (auto-generated; numbers only)", "",
     f"delta = {DELTA}; K = {a.K} thresholds; Bonferroni; calibration = train+dev OOF; test = eval scored once.", "",
     "## Eval-score reproduction check", ""]
for s_, c_ in checks.items():
    L.append(f"- {s_}: ok={c_['ok']}, n_oof={c_['n_oof']}, n_eval={c_['n_eval']}, bands={c_['bands_calibration_groups']}")
L += ["", "## Validity on train+dev resplits (violation = realised FP share on the held-out half > alpha)", ""]
piv = Vd.pivot_table(index=["system", "score", "method"], columns="alpha", values="violation_rate")
L.append(piv.round(3).to_string()); L.append("")
piv = Vd.pivot_table(index=["system", "score", "method"], columns="alpha", values="mean_coverage")
L += ["Mean coverage on the held-out half:", "", piv.round(3).to_string(), ""]
L += ["## Test set (eval), risk model, alpha = 0.30", ""]
sub = T[(T.alpha == 0.30)][["system", "score", "method", "coverage", "fp_share", "fp_share_ci95", "recall", "F05",
                             "fp_share_LOW", "fp_share_MID", "fp_share_HIGH"]]
L.append(sub.round(4).to_string(index=False))
open(f"{OD}/SUMMARY_stage2.md", "w").write("\n".join(L) + "\n")
log("STAGE2 DONE", round(time.time() - T0, 1), "s ->", OD)
