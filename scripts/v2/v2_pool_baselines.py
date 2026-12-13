#!/usr/bin/env python3
"""v2f POOL BASELINES (classifier isolation, confidence-aware ESC, OOF replication of the ordering), built on the v2 POOL FEATURE-GROUP ABLATION (pool construction identical to v2 STAGE 1): over-generate then select. Merge the candidate edits of B1 (Whisper-small + DD + BART) and Q (same Whisper-small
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
Usage (sgec-c env): EXP_DIR=... python -I v2_pool_baselines.py [--n_boot 1000]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from v2_common import C, R, EXP, OUT, CORPUS, SEED_V2, Frozen, SYSTEMS, pc, pv, f05, log, ltt_pvals

ap = argparse.ArgumentParser(); ap.add_argument("--n_boot", type=int, default=1000)
ap.add_argument("--preflight_only", action="store_true"); ap.add_argument("--tag", default="pool_baselines")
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

# ---------------- ESC-style baseline vs the cascade-aware risk model on the SAME pool, folds and threshold protocol
# ESC (Qorib, Na & Ng, NAACL 2022): edit-level binary classification with logistic regression; features = for every base system,
# a one-hot of the edit type set only if that system proposed the edit (system x type indicators).
d = pd.concat([pool["train"], pool["dev"]], ignore_index=True); e = pool["eval"].reset_index(drop=True)
N_TD = int(pd.concat([U_all["train"], U_all["dev"]]).sum()); N_EV = int(U_all["eval"].sum()); nrefE = U_all["eval"]
TYPES = sorted(d["type"].astype(str).unique())


def _nm(ty):   # LightGBM rejects JSON special characters (e.g. ":" in ERRANT types) in feature names
    import re as _re
    return _re.sub(r"[^A-Za-z0-9]", "_", ty)


def esc_feats(D):
    t = D["type"].astype(str).values
    return pd.DataFrame({f"esc_{s_}_{_nm(ty)}": ((D[f"from_{s_}"].values == 1) & (t == ty)).astype(int) for s_ in ["b1", "q"] for ty in TYPES}, index=D.index)


d = pd.concat([d, esc_feats(d)], axis=1); e = pd.concat([e, esc_feats(e)], axis=1)
ESC = [f"esc_{s_}_{_nm(ty)}" for s_ in ["b1", "q"] for ty in TYPES]
assert len(set(ESC)) == len(ESC)
PROV = ["from_b1", "from_q", "n_sys"]
QOWN = [f"q_{k}" for k in QCOLS]
G_ = C.GROUPS
FULL = ALLC + PROV + QOWN
MODELS = {"risk_full": ("lgbm", FULL),
          "risk_lr": ("lr", FULL),
          "esc_lr": ("lr", ESC),
          "esc_lgbm": ("lgbm", ESC),
          "esc_conf_lr": ("lr", ESC + G_["GEC"] + QOWN),
          "conf_edit_prov_lgbm": ("lgbm", [c for c in FULL if c not in G_["ASR"] + G_["DD"]]),
          "edit_prov_only": ("lgbm", G_["EDIT"] + PROV)}
PAIRS = [("risk_full", m) for m in MODELS if m != "risk_full"] + [
    ("edit_prov_only", "esc_lr"), ("esc_lgbm", "esc_lr"), ("esc_conf_lr", "esc_lr"), ("risk_lr", "esc_conf_lr")]
y = d["false_feedback"].values; fl = C.folds(d)
fold_id = np.zeros(len(d), int)
for k, (_, b) in enumerate(fl):
    fold_id[b] = k
nrefTD = pd.concat([U_all["train"], U_all["dev"]])
nrefTD = nrefTD.groupby(level=0).sum()


def sel_tp(df_, m_):
    """displayed matched edits, counted once per reference edit"""
    yy = df_["false_feedback"].values
    return int(df_.loc[m_ & (yy == 0), ["utt_id", "matched_ref_idx"]].drop_duplicates().shape[0])


OUTM = {}; SEL = {}; THR = {}; OOFSEL = {}
for name, (kind, cols) in MODELS.items():
    so, ch = C.cv_scores(d, kind, cols, fl)
    k_ = conflicts_keep(d, so); dk_ = d[k_].reset_index(drop=True); sok = so[k_]; fk = fold_id[k_]
    TH = thresholds(dk_["false_feedback"].values, sok, N_TD)
    # ---- honest OOF operating points: for each outer fold, thresholds chosen on the kept OOF edits of the OTHER folds
    show = {pol: np.zeros(len(dk_), bool) for pol in ["F05max", "fpshare<=0.30"]}
    for f in range(len(fl)):
        oth = fk != f; gf = set(dk_.loc[fk == f, "group"]); n_oth = int(nrefTD.drop(index=[g for g in gf if g in nrefTD.index]).sum())
        th_f = thresholds(dk_["false_feedback"].values[oth], sok[oth], n_oth)
        for pol in show:
            show[pol] |= (fk == f) & (sok <= th_f[pol])
    yk = dk_["false_feedback"].values
    oof_ops = {}
    for pol, m_ in show.items():
        n_ = int(m_.sum()); tp_ = sel_tp(dk_, m_); P_ = tp_ / n_ if n_ else np.nan; R_ = tp_ / N_TD
        oof_ops[pol] = dict(n_shown=n_, TP=tp_, FP=int((m_ & (yk == 1)).sum()), P=P_, R=R_, F05=f05(P_, R_) if n_ else 0.0)
    OOFSEL[name] = (dk_, show)
    p_, inner_ = C.tune(kind, cols, d)
    se = C.fit_predict(kind, cols, p_, d, e)[0]
    ke = conflicts_keep(e, se); ek_ = e[ke].reset_index(drop=True); sek = se[ke]
    yy = ek_["false_feedback"].values
    OUTM[name] = dict(kind=kind, n_features=len(cols), oof_auroc=float(roc_auc_score(y, so)), eval_auroc=float(roc_auc_score(e["false_feedback"], se)),
                      final_params=p_, thresholds=TH, conflicts_removed_eval=int((~ke).sum()), oof_honest=oof_ops,
                      eval={k: op(yy, sek, N_EV, t, ek_) for k, t in TH.items()})
    out = ek_[["utt_id", "utt_idx", "edit_idx", "group", "o_start", "o_end", "c_start", "c_end", "from_b1", "from_q", "false_feedback", "matched_ref_idx"]].copy()
    out["src"] = np.where(out["from_b1"] == 1, "B1", "Q"); out["score"] = sek
    out.to_csv(f"{OD}/{name}_eval_kept.csv", index=False)
    SEL[name] = (ek_, sek); THR[name] = TH
    log(name, "OOF AUROC", round(OUTM[name]["oof_auroc"], 4), "eval F05@F05max", round(OUTM[name]["eval"]["F05max"]["F05"], 4),
        "honest OOF F05", round(oof_ops["F05max"]["F05"], 4), f"({time.time() - T0:.0f}s)")
json.dump({k: v for k, v in THR.items()}, open(f"{OD}/thresholds.json", "w"), indent=1, default=str)

# ---- local-only matrices for v2_ltt_deployed.py (corpus-derived features: never zipped or uploaded)
LOC = f"{OD}/_local_matrices"; os.makedirs(LOC, exist_ok=True)
KEEPC = sorted(set(FULL + ["utt_id", "group", "o_start", "o_end", "false_feedback", "matched_ref_idx"]))
d[KEEPC].to_pickle(f"{LOC}/pool_trdev.pkl"); e[KEEPC].to_pickle(f"{LOC}/pool_eval.pkl")
nrefTD.to_pickle(f"{LOC}/nref_trdev.pkl"); U_all["eval"].groupby(level=0).sum().to_pickle(f"{LOC}/nref_eval.pkl")
json.dump(dict(FULL=FULL, params=OUTM["risk_full"]["final_params"]), open(f"{LOC}/pool_cols.json", "w"))


def boot(sel_fn, names, groups, nref_s, B, seed):
    rng = np.random.RandomState(seed); BS = {}
    gi = {nm: {g: np.where(sel_fn(nm)[0]["group"].values == g)[0] for g in groups} for nm in names}
    for _ in range(B):
        gs = rng.choice(groups, len(groups), replace=True); nr = sum(nref_s.get(g, 0) for g in gs)
        for nm in names:
            yield_ = sel_fn(nm)
            for pol, (df_, s_or_m, thr) in yield_[1].items():
                idx = np.concatenate([gi[nm][g] for g in gs]); yy = df_["false_feedback"].values[idx]
                m_ = (s_or_m[idx] <= thr) if thr is not None else s_or_m[idx]
                n_ = int(m_.sum()); tp_ = int(((yy == 0) & m_).sum()); P_ = tp_ / n_ if n_ else np.nan; R_ = tp_ / nr
                BS.setdefault((nm, pol, "F05"), []).append(f05(P_, R_) if n_ else 0.0)
                BS.setdefault((nm, pol, "P"), []).append(P_); BS.setdefault((nm, pol, "R"), []).append(R_)
    return BS


def ev_sel(nm):
    df_, s_ = SEL[nm]; return df_, {pol: (df_, s_, THR[nm][pol]) for pol in ["F05max", "fpshare<=0.30"]}


def oof_sel(nm):
    df_, show = OOFSEL[nm]; return df_, {pol: (df_, show[pol], None) for pol in show}


gE = np.array(sorted(set(U_all["eval"].index) | set(e["group"])))
gT = np.array(sorted(set(nrefTD.index) | set(d["group"])))
BSE = boot(ev_sel, list(MODELS), gE, U_all["eval"], a.n_boot, SEED_V2)
BST = boot(oof_sel, list(MODELS), gT, nrefTD, a.n_boot, SEED_V2 + 1)
tests = {}
for A_, B_ in PAIRS:
    for pol in ["F05max", "fpshare<=0.30"]:
        for mm in ["F05", "R", "P"]:
            for tag, BS, pt in [("eval", BSE, lambda n: OUTM[n]["eval"][pol][mm]), ("oof_honest", BST, lambda n: OUTM[n]["oof_honest"][pol][mm])]:
                dl = np.array(BS[(A_, pol, mm)], float) - np.array(BS[(B_, pol, mm)], float)
                tests[f"{tag}|{A_}_minus_{B_}|{pol}|{mm}"] = dict(diff=pt(A_) - pt(B_), ci95=pc(dl), p=pv(dl))
json.dump(dict(models=OUTM, paired_tests=tests, n_boot=a.n_boot, types=TYPES, seconds=round(time.time() - T0, 1)),
          open(f"{OD}/pool_baselines_results.json", "w"), indent=1, default=str)
L = ["# v2f pool baselines (same pool, folds, conflict rule and threshold protocol; label-based; auto-generated)", "",
     "| model | kind | features | OOF AUROC | eval AUROC | eval F05 (F05max) | eval P | eval R | eval R at FP<=30% | honest-OOF F05 | honest-OOF R at FP<=30% |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for nm, v in OUTM.items():
    ev_, oo = v["eval"], v["oof_honest"]
    L.append(f"| {nm} | {v['kind']} | {v['n_features']} | {v['oof_auroc']:.4f} | {v['eval_auroc']:.4f} | {ev_['F05max']['F05']:.4f} | "
             f"{ev_['F05max']['P']:.4f} | {ev_['F05max']['R']:.4f} | {ev_['fpshare<=0.30']['R']:.4f} | {oo['F05max']['F05']:.4f} | {oo['fpshare<=0.30']['R']:.4f} |")
L += ["", "## Paired grouped bootstrap (eval = test responses; oof_honest = train+dev responses, thresholds from other folds)", ""]
for k, v in tests.items():
    if k.endswith("|F05") or "fpshare" in k and k.endswith("|R"):
        L.append(f"- {k}: diff={v['diff']:.4f} CI95={[round(x, 4) if x is not None else None for x in v['ci95']]} p={v['p']}")
open(f"{OD}/SUMMARY_pool_baselines.md", "w").write("\n".join(L) + "\n")
log("POOL BASELINES DONE", round(time.time() - T0, 1), "s ->", OD)
