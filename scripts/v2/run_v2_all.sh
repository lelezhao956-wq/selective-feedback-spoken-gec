#!/bin/bash
# Multi-system pool, ESC-style baseline, ablations and LTT risk control (Sections 4.7, 5.6, 5.7; Tables 14-16).
# Prerequisite: steps 1-4 of code/README.md have been run, so that $EXP_DIR/05_runs/ holds the B1, W (large-v3) and
# Q (Qwen2.5-7B) features, out-of-fold scores and frozen models, and $EXP_DIR/06_results/ holds their eval json files.
# Outputs are written to $EXP_DIR/12_v2_experiments/<tag>/. Seed: 20261125 (v2_common.SEED_V2).
# Required environment variables:
#   EXP_DIR       work directory used for steps 1-4
#   CORPUS_DIR    Speak & Improve Corpus 2025 root (licensed)
#   PY            python of the sgec-c conda env      (e.g. ~/miniconda3/envs/sgec-c/bin/python)
#   PYS           python of the sandi-all conda env   (official Spoken ERRANT scorer)
# Optional: ORIG_SCRIPTS (defaults to the scripts/ folder next to this one).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${EXP_DIR:?set EXP_DIR}"; : "${CORPUS_DIR:?set CORPUS_DIR}"; : "${PY:?set PY}"; : "${PYS:?set PYS}"
export EXP_DIR CORPUS_DIR ORIG_SCRIPTS="${ORIG_SCRIPTS:-$(dirname "$HERE")}"
mkdir -p "$EXP_DIR/12_v2_experiments"; LOG="$EXP_DIR/12_v2_experiments/run_log_v2_all.txt"
run() { echo "== $* ($(date))" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; }
echo "start $(date)" | tee "$LOG"
# 1. Pool construction, single-system and pool selection (Table 14, Pool/B1/Qwen rows); official re-scoring   [~15-30 min]
run "$PY"  "$HERE/v2_stage1_merge.py"     --tag stage1_v3
run "$PYS" "$HERE/v2_official_check.py"   --tag stage1_v3
# 2. LTT-CLT / Hoeffding / WSR, band-wise variant, 1,000 resplits, test once (Table 16, Section 5.7 para 1, 4, 5)  [~5-15 min]
run "$PY"  "$HERE/v2_stage2_conformal.py" --tag stage2_v3 --pool_dir stage1_v3
# 3. ESC-style LR baseline on the same pool + official re-scoring (Table 14 ESC rows; Section 5.6 para 2)          [~10 min]
run "$PY"  "$HERE/v2_esc.py"              --tag esc_compare
run "$PYS" "$HERE/v2_official_esc.py"     --tag esc_compare
# 4. Feature-group ablations (Table 15, first six rows)                                                           [~3-6 min]
run "$PY"  "$HERE/v2_pool_ablation.py"    --tag pool_ablation
# 5. Classifier / baseline controls and CV rankings (Table 15, last four rows; Section 5.6 para 3)                [~2 min]
run "$PY"  "$HERE/v2_pool_baselines.py"   --tag pool_baselines
# 6. Fixed-model exchangeability check, fixed-sequence and margin variants (Section 5.7 para 2-3); needs step 5     [~2-50 min]
run "$PY"  "$HERE/v2_ltt_deployed.py"     --tag ltt_deployed
echo "end $(date)" | tee -a "$LOG"
