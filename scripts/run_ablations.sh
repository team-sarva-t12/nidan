#!/usr/bin/env bash
# One-variable arms are explicit so inherited environment values cannot confound the matrix.
set -euo pipefail
cd "$(dirname "$0")/.."
base=(NIDAN_LLM_PROVIDER="${NIDAN_LLM_PROVIDER:-offline}" NIDAN_DATA_SOURCE="${NIDAN_DATA_SOURCE:-fixtures}"
  NIDAN_RECONCILE_MODE=agent NIDAN_UNIFIED_MODE=false NIDAN_ENABLE_EXPERIENCE=true
  NIDAN_ENABLE_KNOWLEDGE=true NIDAN_ENABLE_DECOYS=false NIDAN_ENABLE_VALIDATOR=true
  NIDAN_ENABLE_RETRY=true NIDAN_ENABLE_TOPOLOGY=true NIDAN_TOOL_SURFACE=curated NIDAN_MAX_TOOL_CALLS=30
  NIDAN_OPAQUE_FRACTION=0.5 NIDAN_ALIAS_FRACTION=0.5 NIDAN_ABSTENTION_THRESHOLD=0.45
  NIDAN_ENTITY_PROBE_LIMIT=3 NIDAN_IMPACT_PROBE_LIMIT=3
  NIDAN_DECOY_PLAUSIBILITY=1.0 NIDAN_CACHE_ENABLED=false)
run_arm() { local name="$1"; shift; env "${base[@]}" "$@" python3 -m nidan.eval.runner --name "$name"; }
run_arm baseline
run_arm q1_unified NIDAN_UNIFIED_MODE=true
run_arm q1_naive NIDAN_RECONCILE_MODE=naive
run_arm q2_no_experience NIDAN_ENABLE_EXPERIENCE=false
run_arm q3_no_knowledge NIDAN_ENABLE_KNOWLEDGE=false
run_arm q3_decoys NIDAN_ENABLE_DECOYS=true
run_arm q4_no_validator NIDAN_ENABLE_VALIDATOR=false
run_arm q5_full_tools NIDAN_TOOL_SURFACE=full
run_arm q6_budget_20 NIDAN_MAX_TOOL_CALLS=20
run_arm q6_budget_45 NIDAN_MAX_TOOL_CALLS=45
run_arm supporting_no_retry NIDAN_ENABLE_RETRY=false
run_arm supporting_no_topology NIDAN_ENABLE_TOPOLOGY=false
run_arm q3_decoys_low NIDAN_ENABLE_DECOYS=true NIDAN_DECOY_PLAUSIBILITY=0.0
run_arm q3_decoys_medium NIDAN_ENABLE_DECOYS=true NIDAN_DECOY_PLAUSIBILITY=0.5
for level in 0.0 0.5 1.0; do
  env "${base[@]}" NIDAN_ENABLE_DECOYS=true NIDAN_DECOY_PLAUSIBILITY="$level" \
    python3 -m nidan.eval.runner --name "retrieval_decoys_$level" --retrieval-only
done
