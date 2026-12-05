#!/usr/bin/env bash
# Draft two-arm payload; submission is held pending identity decision and slot clearance.
set -euo pipefail
: "${DLIO_TF_APP_ROOT:?}" "${DLIO_RUNTIME_ROOT:?}" "${TF_RUN_PREFIX:?}"
export LF_TREE="${LF_TREE:-/p/vast1/izzet/worktrees/dfsuite/worktree-quiet-forest-f01d}"
export NODES=16 PPN=4 EPOCHS=3 FILES=6144 SAMPLES=512 COMP=0.00936
export JOB_SYNC=1 LIVEFLOW_AGENT_EOS_WAIT_S=300
export DATA=/p/lustre5/izzet/dlio-benchmark-test/cosmoflow_v100_tfrecord_6144_512/data
root=/p/lustre5/izzet/liveflow-validation/dlio-tf
overall=0
for arm in auto liveflow; do
  export RUN_ID="${TF_RUN_PREFIX}-${arm}" RUN_DIR="$root/${TF_RUN_PREFIX}-${arm}"
  mkdir -p "$RUN_DIR"
  cp "$DLIO_TF_APP_ROOT/examples/liveflow/tf_cosmoflow/run_arm.sh" "$RUN_DIR/run_arm.sh"
  if [[ "$arm" == auto ]]; then
    export ARM_KIND=obs EVAL_READER_CLASS=TFReaderAutotune JOB_LEVEL=0
  else
    export ARM_KIND=loop EVAL_READER_CLASS= JOB_LEVEL=1
  fi
  export ARM_RT=4 ARM_CT=1 ARM_PF=2
  # Arms are independent: one arm's teardown crash or failure never skips the other. run_arm.sh's nonzero exit is recorded, not fatal.
  run_rc=0
  bash "$RUN_DIR/run_arm.sh" > "$RUN_DIR/arm-driver.log" 2>&1 || run_rc=$?   # set -e must not end the pilot after arm 1 (pilot2 lost the LF arm this way)
  echo "arm=$arm run_arm_exit=$run_rc" >> "$RUN_DIR/arm-driver.log"
  python3 "$DLIO_TF_APP_ROOT/examples/liveflow/tf_cosmoflow/arm_status.py" "$RUN_DIR" 64 3 49152 "$ARM_KIND" \
    || { echo "ARM $arm FAILED completion rule: see $RUN_DIR/ARM-STATUS.json" >&2; overall=1; }
  if [[ "$arm" == liveflow ]]; then
    # Run-time safety gate: FAIL the LF arm on any mid-epoch RT apply or per-rank epoch step/count mismatch.
    mapfile -t _logs < <(grep -rl -E "LF_LOADER_BUILD|LF_EPOCH_STEPS" "$RUN_DIR" --include='*.log' --include='*.out' --include='*.txt' 2>/dev/null)
    python3 "$DLIO_TF_APP_ROOT/examples/liveflow/tf_cosmoflow/reduce_safety.py" "${_logs[@]}" > "$RUN_DIR/SAFETY.json" \
      || { echo "LF arm FAILED safety reducer: see $RUN_DIR/SAFETY.json" >&2; overall=3; }
  fi
done
exit $overall
