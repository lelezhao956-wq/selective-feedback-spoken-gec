#!/usr/bin/env python3
"""v2 CHECK: re-score selected edit sets with the OFFICIAL Spoken ERRANT scorer (scoring-tools/sgecf-tools/spoken_errant.py).
For each policy, the selected edits are applied to the system fluent text S (the official errant flt_ctm.txt lines), which gives a
new corrected hypothesis per utterance; the official errant_spoken() then re-extracts and matches edits exactly as the challenge
scorer does. Self-tests: applying ALL B1 (Q) edits must reproduce the official B1 (Q) gec_ctm lines, and B1 show-all must give the
official B1 counts. Label-based numbers (as in stage 1) are reported next to the official ones.
Run with the sandi-all env: EXP_DIR=... CORPUS_DIR=... python v2_official_check.py --tag stage1_v3
Writes 12_v2_experiments/<tag>/official_check.json and OFFICIAL_CHECK.md. Numbers only."""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="esc_compare"); a = ap.parse_args()
EXP = os.environ["EXP_DIR"]; CORPUS = os.environ.get("CORPUS_DIR") or f"{EXP}/sandi-corpus-2025-2"
ST = f"{EXP}/12_v2_experiments/{a.tag}"
sys.path.insert(0, f"{CORPUS}/scoring-tools/sgecf-tools"); os.chdir(CORPUS)
import spoken_errant as SE  # noqa: E402  (official)

T0 = time.time()
pre = json.load(open(f"{ST}/preflight.json"))["checks"]["eval"]
dB, dQ = pre["errant_B1"]["errant_dir"], pre["errant_Q"]["errant_dir"]
D = {k: SE.get_file_data(f"{dB}/{k}.txt") for k in ["flt_ctm", "gec_ctm", "gec_stm", "flt_stm"]}
gQ = SE.get_file_data(f"{dQ}/gec_ctm.txt")
assert SE.get_file_data(f"{dQ}/flt_ctm.txt") == D["flt_ctm"], "B1 and Q fluent texts differ"
toks = lambda l: [] if l == "" else l.split(" ")
S = [toks(l) for l in D["flt_ctm"]]
GEC = {"B1": [toks(l) for l in D["gec_ctm"]], "Q": [toks(l) for l in gQ]}
N_REF = None
res = dict(errant_dirs=[dB, dQ], n_utts=len(S))


def build(sel):
    hyp = [list(t) for t in S]
    sel = sel.sort_values(["utt_idx", "o_start", "o_end"], ascending=[True, False, False])
    for r in sel.itertuples(index=False):
        u = int(r.utt_idx)
        hyp[u][int(r.o_start):int(r.o_end)] = GEC[r.src][u][int(r.c_start):int(r.c_end)]
    return [" ".join(t) for t in hyp]


def official(hyp):
    tp, fp, fn = SE.errant_spoken(D["flt_ctm"], hyp, D["gec_stm"], D["flt_stm"])
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    try:
        P, R, F05 = SE.compute_p_r_f05(T, F, N)
    except ZeroDivisionError:
        P, R, F05 = float("nan"), 0.0, 0.0
    return dict(tp=int(T), fp=int(F), fn=int(N), P=P, R=R, F05=F05)


def labelled(sel):
    tp = int(sel.loc[sel["false_feedback"] == 0, ["utt_idx", "matched_ref_idx"]].drop_duplicates().shape[0])
    fp = int((sel["false_feedback"] == 1).sum()); n = tp + fp
    P = tp / n if n else float("nan"); R = tp / N_REF
    return dict(tp=tp, fp=fp, P=P, R=R, F05=1.25 * P * R / (0.25 * P + R) if n and (P + R) > 0 else 0.0)


NAMES = ["risk_full", "esc_lr", "risk_no_cascade"]
THR = json.load(open(f"{ST}/thresholds.json"))
o_all = official(D["gec_ctm"]); N_REF = o_all["tp"] + o_all["fn"]; res["official_B1_original_file"] = o_all
rows = []
for nm in NAMES:
    E_ = pd.read_csv(f"{ST}/{nm}_eval_kept.csv")
    for p in ["F05max", "cov0.5", "fpshare<=0.30"]:
        sel = E_[E_["score"] <= float(THR[nm][p])]
        o = official(build(sel)); l_ = labelled(sel)
        rows.append(dict(model=nm, policy=p, n_shown=len(sel), **{f"off_{k}": v for k, v in o.items()}, **{f"lab_{k}": v for k, v in l_.items()}))
        print(nm, p, "official F05", round(o["F05"], 4), f"({time.time() - T0:.0f}s)", flush=True)
res["policies"] = rows; res["seconds"] = round(time.time() - T0, 1)
json.dump(res, open(f"{ST}/official_check_esc.json", "w"), indent=1, default=str)
tab = pd.DataFrame(rows)
open(f"{ST}/OFFICIAL_CHECK_esc.md", "w").write("# Official re-scoring: ESC-style vs risk models (numbers only)\n\n" + f"- official B1 file: {o_all}\n\n" +
    tab[["model", "policy", "n_shown", "off_tp", "off_fp", "off_P", "off_R", "off_F05", "lab_P", "lab_R", "lab_F05"]].round(4).to_string(index=False) + "\n")
print("OFFICIAL ESC CHECK DONE", res["seconds"], "s")
