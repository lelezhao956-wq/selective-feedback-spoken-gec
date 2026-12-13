#!/usr/bin/env python3
"""v2 STAGE 1: over-generate then select. Merge the candidate edits of B1 (Whisper-small + DD + BART) and Q (same Whisper-small
+ DD, Qwen2.5-7B correction) into one pool, train the risk model on the pool, resolve conflicting edits, and select.

Why B1 and Q can be merged directly: both correct the SAME system fluent text S (same ASR + DD), so every ERRANT edit is
defined on the same source tokens and is matched against the same reference edits; an edit's TP/FP label does not depend on the
other edits of the hypothesis (official edit-equality matching). Checked below: identical reference counts per response,
identical utterance index, and (if the official errant files are found) identical flt_ctm.txt lines.

Pool construction (label-free): edit key = (utt_id, o_start, o_end, correction tokens); if the official errant gec_ctm.txt
files are not found, the fallback key is (utt_id, o_start, o_end, ERRANT type, c_len) and possible collisions are reported.
Features: the 38 stage-C features from the proposing system (B1 row if B1 proposed it; otherwise the BART-rescored Q row,
features_bart, so the GEC features are BART-based for every edit) + provenance (from_b1, from_q, n_sys) + Qwen's own
teacher-forced GEC features (q_*; missing for B1-only edits).
Conflicts: two edits in an utterance conflict if their source spans overlap (or both insert at the same position); within each
conflict the lower-risk edit is kept (greedy by ascending risk). Displayed TPs are counted once per reference edit.
Protocol: nested grouped CV on train+dev exactly as c_model.py (same folds function, grids, seed); thresholds chosen on OOF;
final model tuned + fitted on all train+dev; eval scored ONCE. No existing file is modified. Outputs: 12_v2_experiments/stage1/.
Usage (sgec-c env): EXP_DIR=... python -I v2_stage1_merge.py [--n_boot 1000]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from v2_common import C, R, EXP, OUT, CORPUS, SEED_V2, Frozen, SYSTEMS, pc, pv, f05, log, ltt_pvals

ap = argparse.ArgumentParser(); ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--preflight_only", action="store_true"); ap.add_argument("--tag", default="stage1")
a = ap.parse_args()
OD = f"{OUT}/{a.tag}"; os.makedirs(OD, exist_ok=True)
T0 = time.time(); INFO = {"checks": {}}
SPL = ["train", "dev", "eval"]
P = {
    "B1": {ds: dict(lab=f"{R}/2026-11-10_B1_{ds}/labels_v4", feat=f"{R}/2026-11-10_C1_features", run=f"{R}/2026-11-10_B1_{ds}")
           for ds in ["train", "dev"]},
    "Q": {ds: dict(lab=f"{R}/2026-11-10_D_Q_{ds}/labels_v4", feat=f"{R}/2026-11-10_D_Q_{ds}/features_bart",
                   own=f"{R}/2026-11-10_D_Q_{ds}/features", run=f"{R}/2026-11-10_D_Q_{ds}") for ds in SPL},
}
P["B1"]["eval"] = dict(lab=f"{R}/2026-11-10_C7_B1_eval/labels_v4", feat=f"{R}/2026-11-10_C7_B1_eval/features", run=f"{R}/2026-11-10_C7_B1_eval")
ALLC = sum(C.GROUPS.values(), [])
QCOLS = C.GROUPS["GEC"]


def find_errant(run):
    """Official errant/*.txt of a run, located via location.txt. Returns dir or None."""
    cands = []
    loc = open(f"{run}/location.txt").read().strip() if os.path.exists(f"{run}/location.txt") else ""
    for line in loc.splitlines():
        for tok in line.replace("=", " ").replace(":", " ").split():
            if "/" in tok:
                bases = [tok, os.path.join(CORPUS, tok), os.path.join(EXP, tok)]
                if "sandi-corpus-2025-2/" in tok:   # corpus folder moved since the run: re-root the path on CORPUS
                    bases.append(os.path.join(CORPUS, tok.split("sandi-corpus-2025-2/", 1)[1]))
                for base in bases:
                    cands += [f"{base}/gec/sgecf-scoring/errant", f"{base}/sgecf-scoring/errant"]
    hits = sorted({c for c in cands if os.path.exists(f"{c}/gec_ctm.txt") and os.path.exists(f"{c}/flt_ctm.txt")})
    return (hits[0] if len(hits) == 1 else None), loc[:300], hits


def lines(p):
    return [l.rstrip("\n").strip() for l in open(p, encoding="utf-8")]


def load(sysname, ds):
    c = P[sysname][ds]
    L = pd.read_csv(f"{c['lab']}/hyp_edit_labels_{ds}.csv")
    F = pd.read_csv(f"{c['feat']}/features_{ds}.csv")
    U = pd.read_csv(f"{c['feat']}/utt_counts_{ds}.csv")
    UI = pd.read_csv(f"{c['lab']}/utt_index_{ds}.csv")
    keep = ["utt_id", "edit_idx", "utt_idx", "o_start", "o_end", "c_start", "c_end", "matched_ref_idx"]
    D = F.merge(L[keep + ["false_feedback"]].rename(columns={"false_feedback": "ff_lab"}), on=["utt_id", "edit_idx"], how="left", validate="1:1")
    assert D["o_start"].notna().all(), f"{sysname} {ds}: features without labels"
    assert (D["ff_lab"] == D["false_feedback"]).all(), f"{sysname} {ds}: label mismatch features vs labels"
    assert len(D) == len(L), f"{sysname} {ds}: {len(D)} feature rows vs {len(L)} label rows"
    D = D.drop(columns=["ff_lab"])
    if sysname == "Q":
        O = pd.read_csv(f"{c['own']}/features_{ds}.csv")[["utt_id", "edit_idx"] + QCOLS]
        D = D.merge(O.rename(columns={k: f"q_{k}" for k in QCOLS}), on=["utt_id", "edit_idx"], how="left", validate="1:1")
    ed, loc, hits = find_errant(c["run"])
    corr = None
    if ed:
        G = lines(f"{ed}/gec_ctm.txt"); S = lines(f"{ed}/flt_ctm.txt")
        if len(G) == len(UI):
            tok = [g.split(" ") for g in G]
            corr = [" ".join(tok[int(i)][int(s):int(e)]) for i, s, e in zip(D["utt_idx"], D["c_start"], D["c_end"])]
        D["_corr"] = corr if corr is not None else None
        return D, U, UI, S, dict(errant_dir=ed, n_lines=len(G), n_utt=len(UI), location_txt=loc, candidates=hits)
    return D, U, UI, None, dict(errant_dir=None, location_txt=loc, candidates=hits)


def conflicts_keep(df, score):
    """Greedy: ascending risk within utterance; keep an edit unless it overlaps an already kept edit."""
    keep = np.zeros(len(df), bool)
    o_s, o_e, u = df["o_start"].values, df["o_end"].values, df["utt_id"].values
    order = np.lexsort((np.random.RandomState(C.SEED).permutation(len(df)), score))
    kept = {}
    for i in order:
        s, e = o_s[i], o_e[i]; ok = True
        for s2, e2 in kept.get(u[i], []):
            if s == e or s2 == e2:   # an insertion: conflicts with an insertion at the same point or a span strictly around it
                p, (q1, q2) = (s, (s2, e2)) if s == e else (s2, (s, e))
                clash = (q1 == q2 == p) or (q1 < p < q2)
            else:
                clash = max(s, s2) < min(e, e2)
            if clash:
                ok = False; break
        if ok:
            keep[i] = True; kept.setdefault(u[i], []).append((s, e))
    return keep


def op(y, s, nref_total, t, df=None):
    m = s <= t; k = int(m.sum()); tp = int(((y == 0) & m).sum())
    if df is not None and tp:
        tp = int(df.loc[m & (y == 0), ["utt_id", "matched_ref_idx"]].drop_duplicates().shape[0])
    Pp = tp / k if k else np.nan; Rr = tp / nref_total
    return dict(coverage=k / len(y), n_shown=k, P=Pp, R=Rr, F05=f05(Pp, Rr) if k else 0.0)


def thresholds(y, s, N):
    cov, Pc, Rc, Fc = C.curve(y, s, N)
    order = np.lexsort((np.random.RandomState(C.SEED).permutation(len(s)), s)); ss = s[order]
    i = int(Fc.argmax()); ok = np.where(1 - Pc <= 0.30)[0]
    return {"F05max": float(ss[i]), "cov0.5": float(ss[int(np.ceil(0.5 * len(s))) - 1]),
            "fpshare<=0.30": float(ss[ok.max()]) if len(ok) else -np.inf, "show_all": np.inf}


# ---------------- load + checks
pool, U_all, single = {}, {}, {}
for ds in SPL:
    B, UB, UIB, SB, iB = load("B1", ds); Qd, UQ, UIQ, SQ, iQ = load("Q", ds)
    ch = dict(errant_B1=iB, errant_Q=iQ, n_B1=len(B), n_Q=len(Qd))
    ch["utt_index_identical"] = UIB.equals(UIQ)
    nb = UB.groupby("group")["n_ref_edits"].sum(); nq = UQ.groupby("group")["n_ref_edits"].sum()
    ch["n_ref_identical"] = bool(nb.sort_index().equals(nq.sort_index())); ch["n_ref_total"] = int(nb.sum())
    ch["flt_ctm_identical"] = (SB == SQ) if (SB is not None and SQ is not None) else "not checked (errant files not found)"
    nsB = B.drop_duplicates("utt_id").set_index("utt_id")["n_src_tokens"]; nsQ = Qd.drop_duplicates("utt_id").set_index("utt_id")["n_src_tokens"]
    common = nsB.index.intersection(nsQ.index)
    ch["n_src_tokens_identical_on_shared_utts"] = bool((nsB[common] == nsQ[common]).all())
    exact = ("_corr" in B and B["_corr"].notna().all() and "_corr" in Qd and Qd["_corr"].notna().all())
    ch["key"] = "exact correction tokens" if exact else "fallback (type, c_len)"
    for D in (B, Qd):
        D["_k2"] = D["_corr"] if exact else D["type"].astype(str) + "|" + D["c_len"].astype(str)
    key = ["utt_id", "o_start", "o_end", "_k2"]
    assert not B.duplicated(key).any() and not Qd.duplicated(key).any(), "duplicate keys inside one system"
    M = B.merge(Qd[key + ["false_feedback", "edit_idx"]].rename(columns={"false_feedback": "ff_q", "edit_idx": "q_edit_idx"}),
                on=key, how="outer", indicator=True)
    both = M["_merge"] == "both"
    ch["n_both"] = int(both.sum()); ch["n_B1_only"] = int((M["_merge"] == "left_only").sum()); ch["n_Q_only"] = int((M["_merge"] == "right_only").sum())
    ch["label_disagreement_on_shared_edits"] = int((M.loc[both, "false_feedback"] != M.loc[both, "ff_q"]).sum())
    qo = Qd.merge(M.loc[M["_merge"] == "right_only", key], on=key)
    Bk = B.merge(M.loc[M["_merge"] != "right_only", key + ["_merge"]], on=key)
    Bk["from_b1"] = 1; Bk["from_q"] = (Bk["_merge"] == "both").astype(int)
    qcols_b = Qd.set_index(key)[[f"q_{k}" for k in QCOLS]]
    Bk = Bk.drop(columns=[c for c in Bk.columns if c.startswith("q_")] + ["_merge"]).join(qcols_b, on=key)
    qo["from_b1"] = 0; qo["from_q"] = 1
    D = pd.concat([Bk, qo], ignore_index=True)
    D["n_sys"] = D["from_b1"] + D["from_q"]; D["ds"] = ds
    pool[ds] = D; U_all[ds] = nb; single[ds] = dict(B1=B, Q=Qd)
    ch["n_pool"] = len(D)
    ch["oracle_TP_refs"] = {nm: int(X.loc[X["false_feedback"] == 0, ["utt_id", "matched_ref_idx"]].drop_duplicates().shape[0])
                            for nm, X in [("B1", B), ("Q", Qd), ("pool", D)]}
    ch["oracle_recall"] = {k: v / ch["n_ref_total"] for k, v in ch["oracle_TP_refs"].items()}
    INFO["checks"][ds] = ch
    log(ds, json.dumps({k: v for k, v in ch.items() if not k.startswith("errant")}, default=str))
json.dump(INFO, open(f"{OD}/preflight.json", "w"), indent=1, default=str)
bad = [ds for ds, ch in INFO["checks"].items() if not (ch["utt_index_identical"] and ch["n_ref_identical"] and ch["flt_ctm_identical"] is not False)]
assert not bad, f"pool checks failed for {bad}: see preflight.json"
if a.preflight_only:
    log("PREFLIGHT ONLY: done"); raise SystemExit(0)

# ---------------- nested grouped CV on the train+dev pool (c_model procedure)
COLS = ALLC + ["from_b1", "from_q", "n_sys"] + [f"q_{k}" for k in QCOLS]
d = pd.concat([pool["train"], pool["dev"]], ignore_index=True)
N_TD = int(pd.concat([U_all["train"], U_all["dev"]]).sum())
y = d["false_feedback"].values
fl = C.folds(d)
S_oof, chosen = C.cv_scores(d, "lgbm", COLS, fl)
S_oof_base, chosen_b = C.cv_scores(d, "lgbm", ALLC, fl)   # ablation: same pool, no provenance / Qwen features
INFO["cv"] = dict(n=len(d), auroc_pool_full=float(roc_auc_score(y, S_oof)), auroc_pool_base=float(roc_auc_score(y, S_oof_base)),
                  chosen=chosen, chosen_base=chosen_b, seconds=round(time.time() - T0, 1))
log("CV", INFO["cv"]["auroc_pool_full"], INFO["cv"]["auroc_pool_base"])
kO = conflicts_keep(d, S_oof)
INFO["cv"]["oof_conflicts_removed"] = int((~kO).sum())
dk = d[kO].reset_index(drop=True); sk = S_oof[kO]
TH = {"pool": thresholds(dk["false_feedback"].values, sk, N_TD)}
oofB = pd.read_csv(SYSTEMS["B1"]["oof"]); oofQ = pd.read_csv(SYSTEMS["Q"]["oof"])
TH["B1"] = thresholds(oofB["false_feedback"].values, oofB["s_risk_lgbm"].values, N_TD)
TH["Q"] = thresholds(oofQ["false_feedback"].values, oofQ["s_risk_lgbm"].values, N_TD)
INFO["thresholds_from_oof"] = TH
INFO["oof_ops"] = {nm: {k: op(yy, ss, N_TD, t, dd) for k, t in TH[nm].items()} for nm, yy, ss, dd in
                   [("pool", dk["false_feedback"].values, sk, dk), ("B1", oofB["false_feedback"].values, oofB["s_risk_lgbm"].values, None),
                    ("Q", oofQ["false_feedback"].values, oofQ["s_risk_lgbm"].values, None)]}

# ---------------- final fit on all train+dev, eval ONCE
p_final, inner = C.tune("lgbm", COLS, d)
e = pool["eval"].reset_index(drop=True)
sE, _ = C.lgb_fit_predict(d[COLS], d["false_feedback"], e[COLS], p_final)
INFO["final"] = dict(params=p_final, inner_auc=inner)
N_EV = int(U_all["eval"].sum()); nrefE = U_all["eval"]
kE = conflicts_keep(e, sE); ek = e[kE].reset_index(drop=True); sEk = sE[kE]
INFO["eval_conflicts_removed"] = int((~kE).sum())
evB = pd.read_csv(f"{R}/2026-11-10_C7_B1_eval/eval_scores_frozen.csv")
qe = pd.read_csv(f"{R}/2026-11-10_D_Q_eval/features/features_eval.csv")
qS = Frozen(SYSTEMS["Q"]["art"]).score(qe)["risk_lgbm"]
SYSE = {"pool": (ek, sEk), "B1": (evB, evB["s_risk_lgbm"].values), "Q": (qe, qS)}
lab_eval = {nm: single["eval"][nm][["utt_id", "edit_idx", "matched_ref_idx"]] for nm in ["B1", "Q"]}
for nm in ["B1", "Q"]:
    df_, s_ = SYSE[nm]
    df_ = df_.merge(lab_eval[nm], on=["utt_id", "edit_idx"], how="left", validate="1:1")
    SYSE[nm] = (df_, s_)
res = {}
for nm, (df_, s_) in SYSE.items():
    yy = df_["false_feedback"].values
    res[nm] = {k: op(yy, s_, N_EV, t, df_) for k, t in TH[nm].items()}
    res[nm]["AUROC"] = float(roc_auc_score(yy, s_)); res[nm]["maxF05_curve"] = float(C.metrics(yy, s_, N_EV)["maxF05"])
INFO["eval"] = res

# precision-recall curves on eval
rows = []
for nm, (df_, s_) in SYSE.items():
    cov, Pc, Rc, Fc = C.curve(df_["false_feedback"].values, s_, N_EV)
    idx = np.unique(np.linspace(0, len(cov) - 1, 101).astype(int))
    rows += [dict(system=nm, coverage=cov[i], precision=Pc[i], recall=Rc[i], F05=Fc[i]) for i in idx]
pd.DataFrame(rows).to_csv(f"{OD}/eval_pr_curves.csv", index=False)

# grouped bootstrap: pool vs B1 and Q, same responses
groups = np.array(sorted(set(nrefE.index) | set(ek["group"]) | set(SYSE["B1"][0]["group"]) | set(SYSE["Q"][0]["group"])))
gi = {nm: {g: np.where(df_["group"].values == g)[0] for g in groups} for nm, (df_, _) in SYSE.items()}
rng = np.random.RandomState(SEED_V2); BS = {}
for _ in range(a.n_boot):
    gs = rng.choice(groups, len(groups), replace=True); nr = sum(nrefE.get(g, 0) for g in gs)
    for nm, (df_, s_) in SYSE.items():
        idx = np.concatenate([gi[nm][g] for g in gs]); yy = df_["false_feedback"].values[idx]; sub = df_.iloc[idx].reset_index(drop=True)
        for k, t in TH[nm].items():
            m_ = op(yy, s_[idx], nr, t, None)
            for mm in ["P", "R", "F05", "coverage"]:
                BS.setdefault((nm, k, mm), []).append(m_[mm])
        BS.setdefault((nm, "curve", "maxF05"), []).append(C.metrics(yy, s_[idx], nr)["maxF05"])
ci = {f"{nm}|{k}|{mm}": pc(v) for (nm, k, mm), v in BS.items()}
tests = {}
for other in ["B1", "Q"]:
    for k in ["F05max", "show_all", "fpshare<=0.30", "cov0.5"]:
        for mm in ["F05", "R", "P"]:
            dlt = np.array(BS[("pool", k, mm)]) - np.array(BS[(other, k, mm)])
            tests[f"pool_minus_{other}|{k}|{mm}"] = dict(diff=res["pool"][k][mm] - res[other][k][mm], ci95=pc(dlt), p=pv(dlt))
    dlt = np.array(BS[("pool", "curve", "maxF05")]) - np.array(BS[(other, "curve", "maxF05")])
    tests[f"pool_minus_{other}|curve|maxF05"] = dict(diff=res["pool"]["maxF05_curve"] - res[other]["maxF05_curve"], ci95=pc(dlt), p=pv(dlt))
INFO["eval_ci95"] = ci; INFO["eval_paired_tests"] = tests
# ---------------- risk-controlled selection (LTT, CLT p-values, Bonferroni) on the conflict-resolved pool and single systems
from scipy.stats import norm


def ltt_threshold(groups, yy, ss, alpha, method, K=50, delta=0.10):
    grid = np.unique(np.quantile(ss, np.linspace(1.0 / K, 1.0, K))); gl = np.array(sorted(set(groups)))
    gi_ = pd.Index(gl).get_indexer(groups); k0 = np.searchsorted(grid, ss, side="left")
    n = np.zeros((len(gl), len(grid) + 1)); fp = np.zeros_like(n)
    np.add.at(n, (gi_, k0), 1); np.add.at(fp, (gi_, k0), yy)
    n = np.cumsum(n, 1)[:, :len(grid)]; fp = np.cumsum(fp, 1)[:, :len(grid)]
    m = np.bincount(gi_, minlength=len(gl)).astype(float)
    p = ltt_pvals(n, fp, m, alpha, delta / len(grid))[method]
    rej = p <= delta / len(grid)
    return float(grid[np.where(rej)[0].max()]) if rej.any() else -np.inf


LTT = {}
calib = {"pool": (dk["group"].values, dk["false_feedback"].values.astype(float), sk),
         "B1": (oofB["group"].values, oofB["false_feedback"].values.astype(float), oofB["s_risk_lgbm"].values),
         "Q": (oofQ["group"].values, oofQ["false_feedback"].values.astype(float), oofQ["s_risk_lgbm"].values)}
for meth in ["ltt_clt", "ltt_wsr"]:
    for alpha in [0.25, 0.30, 0.35]:
        for nm, (gg, yy, ss) in calib.items():
            t = ltt_threshold(gg, yy, ss, alpha, meth)
            df_, s_ = SYSE[nm]; m_ = op(df_["false_feedback"].values, s_, N_EV, t, df_)
            m_["fp_share"] = 1 - m_["P"] if m_["n_shown"] else None
            LTT[f"{meth}|{nm}|alpha={alpha}"] = dict(threshold=t, **m_)
            TH[nm][f"{meth}_a{alpha}"] = t
INFO["ltt_eval"] = LTT
dk.assign(s_risk_lgbm=sk)[["ds", "utt_id", "edit_idx", "group", "false_feedback", "s_risk_lgbm"]].to_csv(f"{OD}/oof_pool_kept.csv", index=False)
INFO["thresholds_all"] = TH
ek_out = ek[["utt_id", "utt_idx", "edit_idx", "group", "o_start", "o_end", "c_start", "c_end", "from_b1", "from_q", "false_feedback", "matched_ref_idx"]].copy()
ek_out["src"] = np.where(ek_out["from_b1"] == 1, "B1", "Q"); ek_out["score"] = sEk
ek_out.to_csv(f"{OD}/eval_pool_edits_kept.csv", index=False)
for nm in ["B1", "Q"]:
    df_, s_ = SYSE[nm]
    o_ = single["eval"][nm][["utt_id", "utt_idx", "edit_idx", "o_start", "o_end", "c_start", "c_end", "false_feedback", "matched_ref_idx"]].copy()
    o_ = o_.merge(pd.DataFrame({"utt_id": df_["utt_id"].values, "edit_idx": df_["edit_idx"].values, "score": s_}), on=["utt_id", "edit_idx"], validate="1:1")
    o_.to_csv(f"{OD}/eval_{nm}_edits.csv", index=False)
INFO["total_seconds"] = round(time.time() - T0, 1)
json.dump(INFO, open(f"{OD}/stage1_results.json", "w"), indent=1, default=str)

tab = pd.DataFrame([dict(system=nm, policy=k, **{m: res[nm][k][m] for m in ["coverage", "n_shown", "P", "R", "F05"]})
                    for nm in res for k in res[nm] if isinstance(res[nm][k], dict)])
tab.to_csv(f"{OD}/eval_operating_points.csv", index=False)
L = ["# Stage 1 summary (auto-generated; numbers only)", "", "## Pool checks", ""]
for ds, ch in INFO["checks"].items():
    L.append(f"- {ds}: key={ch['key']}; utt_index_identical={ch['utt_index_identical']}; n_ref_identical={ch['n_ref_identical']}; "
             f"flt_ctm_identical={ch['flt_ctm_identical']}; B1={ch['n_B1']} Q={ch['n_Q']} both={ch['n_both']} pool={ch['n_pool']}; "
             f"label disagreement on shared={ch['label_disagreement_on_shared_edits']}; oracle recall={json.dumps({k: round(v, 4) for k, v in ch['oracle_recall'].items()})}")
L += ["", f"OOF AUROC pool (full features) = {INFO['cv']['auroc_pool_full']:.4f}; without provenance/Qwen features = {INFO['cv']['auroc_pool_base']:.4f}",
      f"Conflicts removed: OOF {INFO['cv']['oof_conflicts_removed']}, eval {INFO['eval_conflicts_removed']}", "",
      "## Eval operating points (thresholds chosen on OOF)", "", tab.round(4).to_string(index=False), "",
      "## Paired bootstrap (pool minus single system), eval", ""]
for k, v in tests.items():
    L.append(f"- {k}: diff={v['diff']:.4f} CI95={[round(x, 4) for x in v['ci95']]} p={v['p']}")
L += ["", "## Risk-controlled selection (LTT; CLT = asymptotic, WSR = finite-sample; delta=0.1), eval", ""]
for k, v in LTT.items():
    L.append(f"- {k}: coverage={v['coverage']:.4f} n_shown={v['n_shown']} FP share={v['fp_share']} recall={v['R']:.4f} F05={v['F05']:.4f}")
open(f"{OD}/SUMMARY_stage1.md", "w").write("\n".join(L) + "\n")
log("STAGE1 DONE", INFO["total_seconds"], "s ->", OD)
