#!/usr/bin/env bash
# One CosmoFlow (DLIO, TFRecord) arm on Tuolumne inside an existing flux allocation.  Identical observation stack in every arm
# (SHM DFTracer + one node agent per node: analyzer,diagnoser); only the loop arm adds the optimizer stage and DFOPTIMIZER_ENABLE=1.
# Env in: RUN_DIR RUN_ID NODES  and the arm: ARM_KIND=obs|loop  ARM_RT ARM_CT ARM_PF  ARM_AT=0|1 (tf.data.AUTOTUNE via DLIO_TF_AUTOTUNE)
# JOB_LEVEL=0|1 (analyzer job-level attribution, loop arms), JOB_SYNC=1 (app per-window job input sync, ALL arms: identical stack).
# Optional: EPOCHS=3 FILES=6144 SAMPLES=512 COMP=0.00936(shipped; 0.0035 only for the C02-comparability pair) PPN=4 WIN=1024 DONTNEED_BETWEEN=1 AT_VLOG=1 (rank-0 tf.data model log)
set -uo pipefail
TREE="${LF_TREE:-/p/vast1/izzet/worktrees/dfsuite/worktree-quiet-forest-f01d}"
APP_ROOT="${DLIO_TF_APP_ROOT:?clean external app checkout required}"
STAGE="${DLIO_RUNTIME_ROOT:?common v4.0.10 runtime required}"
READER="${EVAL_READER_CLASS:-}"
[[ "$READER" != TFReaderAutotune ]] || READER=dlio_benchmark.reader.tf_reader_autotune.TFReaderAutotune
[[ -z "$READER" || "$READER" == dlio_benchmark.reader.tf_reader_autotune.TFReaderAutotune ]] || { echo "Unsupported canonical reader selector" >&2; exit 2; }
if [[ "${DLIO_TF_DRY_RUN:-0}" == 1 ]]; then
  export EVAL_READER_CLASS="$READER"
  exec python3 "$APP_ROOT/examples/liveflow/tf_cosmoflow/plan.py"
fi
[[ "${RUN_DIR:?}" == /p/lustre5/izzet/liveflow-validation/dlio-tf/* ]] || { echo "Raw outputs must remain on Lustre5" >&2; exit 2; }
source "$TREE/liveflow_shm/tests/cluster_env.sh"
source "$TREE/liveflow_validation/common_env.sh"
set +e
RUN_DIR="${RUN_DIR:?}"; RUN_ID="${RUN_ID:?}"; N="${NODES:?}"; PPN="${PPN:-4}"; RANKS=$((N * PPN))
ARM_KIND="${ARM_KIND:-obs}"; ARM_RT="${ARM_RT:-4}"; ARM_CT="${ARM_CT:-1}"; ARM_PF="${ARM_PF:-2}"; ARM_AT="${ARM_AT:-0}"
EPOCHS="${EPOCHS:-3}"; FILES="${FILES:-6144}"; SAMPLES="${SAMPLES:-512}"; COMP="${COMP:-0.00936}"; WIN="${WIN:-1024}"
DATA="${DATA:-/p/lustre5/izzet/dlio-benchmark-test/cosmoflow_v100_tfrecord_6144_512/data}"
[[ "$DATA" == /p/lustre5/izzet/dlio-benchmark-test/cosmoflow_v100_tfrecord_6144_512/data ]] || { echo "Production dataset path must not change" >&2; exit 2; }
[[ -z "$READER" || "$ARM_KIND" == obs ]] || { echo "Canonical AUTOTUNE must be controller-off" >&2; exit 2; }
mkdir -p "$RUN_DIR"
load_tuolumne_runtime
source "$STAGE/runtime-tuo.sh"
APPY="$VENV_DLIO/bin/python"; LF_PY="${LF_VENV:-$VENV_STORMER}/bin/python"
S="$LIVEFLOW_SHADOW_DIR"
CXX_DIR=/usr/tce/packages/python/python-3.11.5/lib
CXX_SHA_APPROVED=e9ef912cb4bbad5e4fbdcae4f311e94df9d1beffed47d9eb7c86a1a902bc26cd
[[ "$(sha256sum "$(readlink -f $CXX_DIR/libstdc++.so.6)" | cut -d' ' -f1)" == "$CXX_SHA_APPROVED" ]] || { echo "C++ runtime hash mismatch" >&2; exit 1; }
[[ -f "$S/dftracer/lib64/libdftracer_core.so" && -d "$DATA/train" ]] || { echo "shadow or data missing" >&2; exit 1; }
prefix="lftf_${RUN_ID//[^[:alnum:]]/_}_$$"
lanes="${LIVEFLOW_SHM_LANES:-64}"; lane_bytes="${LIVEFLOW_SHM_LANE_BYTES:-8388608}"
export LD_LIBRARY_PATH="$CXX_DIR:${LD_LIBRARY_PATH:-}"
# Oct-6 TF job-level pattern (tfjob-20261006-*): ONE venv per process and no venv site-packages on PYTHONPATH. The agent runs from
# liveio-stormer-optimization (has dask 2024.12.1); the app from liveio-dlio-optimization. The campaign agent venv has no dask.
PYP="$S:$APP_ROOT:$LIVEFLOW_RUNTIME_SITE:$LIVEFLOW_SHM_DIR/python"
case "$ARM_KIND" in
  obs)  APP_OPT=0; AGENT_STAGES=analyzer,diagnoser ;;
  loop) APP_OPT=1; AGENT_STAGES=analyzer,diagnoser,optimizer; export LIVEFLOW_TF_RT_EPOCH_ONLY=1 ;;
  *) echo "unknown ARM_KIND=$ARM_KIND" >&2; exit 2 ;;
esac
# LiveFlow v1 DLIO-TF: declared families {storage, decode}; computation_threads is registered (opt-in seam) in every arm so the
# decode family is declared identically; only the loop arm lets the optimizer act.
LFENV=(LIVEFLOW_PRESET=liveflow-v1 LIVEFLOW_WORKLOAD=dlio-tf DFOPTIMIZER_ALGO=cbandit DFOPTIMIZER_REGISTER_COMPUTATION_THREADS=1
       DFOPTIMIZER_CBANDIT_STRICT_EXPLORE=1 LIVEFLOW_REQUIRE_PLAN=0 LIVEFLOW_AGENT_DEBUG=1 DFOPTIMIZER_BOOTSTRAP_DLIO=1 LIVEFLOW_CTX_PER_RANK=1
       LIVEFLOW_SHADOW_DIR="$S" LIVEFLOW_TRANSPORT=liveflow LIVEFLOW_SHM_DIR="$TREE/liveflow_shm" LIVEFLOW_SHM_PREFIX="$prefix"
       LIVEFLOW_SHM_LANES="$lanes" LIVEFLOW_SHM_LANE_BYTES="$lane_bytes" LIVEFLOW_SHM_PYTHONPATH="$TREE/liveflow_shm/python"
       LIVEFLOW_PERSIST_TRACES="$RUN_DIR/traces" LIVEFLOW_PERSIST_TRACE_QUEUE_RECORDS=4096
       # Job-level layer: JOB_LEVEL=1 lets the analyzer attribute peer-explained barrier wait to input (agents); the per-node ablation keeps 0.
       LIVEFLOW_JOB_LEVEL="${JOB_LEVEL:-0}"
       # The planner's starting configuration is the arm's own (the shipped Original), never the bootstrap default.
       DFOPTIMIZER_BOOTSTRAP_READ_THREADS="$ARM_RT" DFOPTIMIZER_BOOTSTRAP_PREFETCH_SIZE="$ARM_PF" DFOPTIMIZER_BOOTSTRAP_COMPUTATION_THREADS="$ARM_CT"
       LIVEFLOW_VERIFY=per_step LIVEFLOW_WINDOW_TARGET_S=10 LIVEFLOW_SIZING=geometric LIVEFLOW_AGENT_FACTS_ONLY=1
       LIVEFLOW_SNAPSHOT_PROOF_FILE="$RUN_DIR/snapshot-import-proof")  # node_agent KeyErrors without it when LIVEFLOW_SNAPSHOT_ROOT is set
# planner2 controls (default: the shipped behaviour of the runtime). VERIFY=per_step|window_mean, WIN_T=<seconds> window target.
[[ -n "${VERIFY:-}" ]] && LFENV+=(LIVEFLOW_VERIFY="$VERIFY")
[[ -n "${WIN_T:-}" ]] && LFENV+=(LIVEFLOW_WINDOW_TARGET_S="$WIN_T")
# Little's-law sizing control: SIZING=littles_law|geometric (default of the runtime: littles_law).
[[ -n "${SIZING:-}" ]] && LFENV+=(LIVEFLOW_SIZING="$SIZING")
[[ -n "${EXTRA_ENV:-}" ]] && LFENV+=($EXTRA_ENV)
mkdir -p "$RUN_DIR/traces"
cmd=("$APPY" -u -m dlio_benchmark.main workload=cosmoflow_v100
  ++workload.workflow.generate_data=False ++workload.workflow.train=True ++workload.workflow.checkpoint=False
  ++workload.dataset.num_files_train="$FILES" ++workload.dataset.num_samples_per_file="$SAMPLES"
  ++workload.dataset.data_folder="$DATA" ++workload.output.folder="$RUN_DIR/dlio"
  ++workload.train.computation_time="$COMP" ++workload.train.epochs="$EPOCHS"
  ++workload.reader.read_threads="$ARM_RT" ++workload.reader.computation_threads="$ARM_CT" ++workload.reader.prefetch_size="$ARM_PF")
if [[ -n "$READER" ]]; then
  cmd+=("++workload.reader.reader_classname=$READER")
fi
printf '%q ' "${cmd[@]}" > "$RUN_DIR/command.txt"; printf '\nARM RT=%s CT=%s PF=%s AT=%s KIND=%s WIN=%s COMP=%s\n' "$ARM_RT" "$ARM_CT" "$ARM_PF" "$ARM_AT" "$ARM_KIND" "$WIN" "$COMP" >> "$RUN_DIR/command.txt"
{ env | sort; } > "$RUN_DIR/environment.txt"
"$APPY" -m pip freeze > "$RUN_DIR/packages.txt" 2>/dev/null
{ printf 'run_id=%s\nhost=%s\nutc=%s\nflux_job=%s\ntree=%s\nshadow=%s\ndata=%s\n' "$RUN_ID" "$(hostname)" "$(date -u +%FT%TZ)" "${FLUX_JOB_ID:-}" "$TREE" "$S" "$DATA";
  for d in dfanalyzer dfdiagnoser dfoptimizer dlio_benchmark; do printf '%s=%s dirty=%s\n' $d "$(git -C $TREE/optimization/$d rev-parse --short HEAD)" "$(git -C $TREE/optimization/$d status --short | wc -l)"; done
  printf 'super=%s\n' "$(git -C $TREE rev-parse --short HEAD)"; } > "$RUN_DIR/provenance.txt"
( find "$TREE/liveflow_shm/python" "$TREE/optimization/dfanalyzer/python" "$TREE/optimization/dfdiagnoser" "$TREE/optimization/dfoptimizer" "$APP_ROOT/dlio_benchmark" \
    -type f \( -name '*.py' -o -name '*.yaml' \) -print0 | sort -z | xargs -0 sha256sum ) > "$RUN_DIR/tree-sources.sha256" 2>/dev/null

TELEM="$TREE/liveflow_shm/sfno/telemetry.sh"
flux exec -r all bash "$TELEM" start "$RUN_DIR" cleanup > "$RUN_DIR/telemetry-start.log" 2>&1 || echo "telemetry start failed" >&2
if [[ "${DONTNEED_BETWEEN:-1}" == 1 ]]; then
  flux exec -r all "$APPY" "$TREE/liveflow_shm/dlio_tf/dontneed_node.py" "$DATA/train" > "$RUN_DIR/dontneed-pre.log" 2>&1
  flux exec -r all bash -c 'echo "$(hostname) Cached_kB_pre_arm=$(awk "/^Cached:/{print \$2}" /proc/meminfo)"' >> "$RUN_DIR/dontneed-pre.log" 2>&1
fi
# ---- shared-memory transport preflight: the selected shadow wins on every node, SHM writer present, no Mofka
flux run -N "$N" --tasks-per-node=1 env PYTHONPATH="$PYP" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$APPY" -c "
import socket, subprocess, sys
import dftracer.dftracer as c
assert c.__file__.startswith('$S'), c.__file__
syms = subprocess.run(['nm','-D','$S/dftracer/lib64/libdftracer_core.so'],capture_output=True,text=True).stdout
assert 'ShmRingWriter' in syms and 'MofkaWriter' not in syms
import dfoptimizer; assert dfoptimizer.__file__.startswith('$STAGE'), dfoptimizer.__file__
import dlio_benchmark; assert dlio_benchmark.__file__.startswith('$APP_ROOT'), dlio_benchmark.__file__
print('ok', socket.gethostname(), c.__file__)" > "$RUN_DIR/shm-preflight.txt" 2>&1
[[ "$(grep -c '^ok ' "$RUN_DIR/shm-preflight.txt")" -eq "$N" ]] || { echo "PREFLIGHT FAIL" >&2; tail -5 "$RUN_DIR/shm-preflight.txt" >&2; exit 1; }
flux run -N "$N" --tasks-per-node=1 bash -c "rm -f /dev/shm/${prefix}.* 2>/dev/null || true"
flux run -N "$N" --tasks-per-node=1 env PYTHONPATH="$PYP" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$LF_PY" -c "
from shm_reader import ShmRingReader
ShmRingReader('${prefix}.trace',   lane_count=${lanes}, lane_bytes=${lane_bytes}, create=True).close()
ShmRingReader('${prefix}.control', lane_count=${lanes}, lane_bytes=65536, create=True).close()"
STOPF="$RUN_DIR/sampler.stop"; rm -f "$STOPF"
flux exec -r all bash "$TREE/liveflow_shm/dlio_tf/sample.sh" "$RUN_DIR" "$STOPF" > /dev/null 2>&1 &
sampler_pid=$!
flux exec -r all --dir "$RUN_DIR" env PYTHONPATH="$PYP" "${LFENV[@]}" DFOPTIMIZER_ENABLE="$APP_OPT" DFOPTIMIZER_EXPECTED_LOCAL_RANKS="$PPN" \
    DFOPTIMIZER_ALLOWED_KNOBS="${ALLOWED_KNOBS:-dlio.read_threads,dlio.computation_threads,dlio.prefetch_size}" \
  "$LF_PY" -u "$LIVEFLOW_SHM_DIR/python/node_agent.py" --stages "$AGENT_STAGES" --timeout "${LIVEFLOW_AGENT_TIMEOUT:-5400}" \
    --hydra-dir "$RUN_DIR/agent" --preset liveflow-v1 --data-folder "$DATA" --num-ranks "$PPN" --drain-grace-ms 4000 \
    --host-suffix --debug --view-types '[window,proc_name]' > "$RUN_DIR/agents.log" 2>&1 &
agent_pid=$!
sleep "${LIVEFLOW_AGENT_WARMUP_SEC:-25}"

VWRAP='if [ "${AT_VLOG:-0}" = 1 ] && [ "${FLUX_TASK_RANK:-0}" = 0 ]; then export TF_CPP_VMODULE=model=2 PYTHONPATH="'"$TREE"'/inventory/tf-autotune/vlog_site:$PYTHONPATH"; fi; exec "$@"'
echo "=== ARM $RUN_ID kind=$ARM_KIND rt=$ARM_RT ct=$ARM_CT pf=$ARM_PF at=$ARM_AT nodes=$N start $(date -u +%FT%TZ)"
flux run --cwd="$RUN_DIR" -N "$N" -n "$RANKS" -o cpu-affinity=off -o mpibind=off -o exit-timeout=10 \
  env PYTHONPATH="$PYP" "${LFENV[@]}" DFOPTIMIZER_ENABLE="$APP_OPT" DFOPTIMIZER_ALLOWED_KNOBS="${ALLOWED_KNOBS:-dlio.read_threads,dlio.computation_threads,dlio.prefetch_size}" \
  LIVEFLOW_JOB_INPUT_SYNC="${JOB_SYNC:-1}" \
  DFTRACER_ENABLE=1 DFTRACER_INIT=FUNCTION DFTRACER_LOG_FILE="$RUN_DIR/dft" DFTRACER_DATA_DIR="$DATA" DFTRACER_INC_METADATA=1 \
  DFTRACER_SHM_PREFIX="$prefix" DFTRACER_TRACE_COMPRESSION=0 DFTRACER_SHM_LANES="$lanes" DFTRACER_SHM_LANE_BYTES="$lane_bytes" \
  DFTRACER_SHM_CONTROL_EVENT_NAMES=window.start,window.stop \
  LIVEFLOW_CTX_PER_RANK=1 DLIO_TF_AUTOTUNE=0 EVAL_READER_CLASS="$READER" DLIO_WINDOW_EVERY_N="$WIN" AT_VLOG="${AT_VLOG:-0}" \
  bash -c "$VWRAP" _ "${cmd[@]}" > "$RUN_DIR/dlio.log" 2>&1
train_rc=$?
touch "$STOPF"
flux exec -r all bash "$TELEM" end "$RUN_DIR" > "$RUN_DIR/telemetry-end.log" 2>&1 || echo "telemetry end failed" >&2
echo "=== ARM $RUN_ID training rc=$train_rc end $(date -u +%FT%TZ)"
grep -h "\[TF_READER\]" "$RUN_DIR/dlio.log" | sort | uniq -c | head -5 > "$RUN_DIR/tf-reader-line.txt"
grep -h "Setting tunable parameter\|Updated ram budget" "$RUN_DIR/dlio.log" > "$RUN_DIR/tfdata-model.log" 2>/dev/null
mkdir -p "$RUN_DIR/eos-publisher-receipt"
flux exec -r all env -u PYTHONPATH PYTHONPATH="$S:$TREE/liveflow_shm/python" LIVEFLOW_SHM_PREFIX="$prefix" LIVEFLOW_SHM_LANES="$lanes" \
    LIVEFLOW_SHM_LANE_BYTES="$lane_bytes" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" LIVEFLOW_EOS_PUBLISHER_RECEIPT_DIR="$RUN_DIR/eos-publisher-receipt" \
  "$LF_PY" "$TREE/liveflow_shm/python/eos_publisher.py" > "$RUN_DIR/eos-publish.log" 2>&1 || echo "eos publish failed"
for ((i = 0; i < ${LIVEFLOW_AGENT_EOS_WAIT_S:-300}; i++)); do kill -0 "$agent_pid" 2>/dev/null || break; sleep 1; done
if kill -0 "$agent_pid" 2>/dev/null; then echo "eos drain timed out; killing agents"; kill "$agent_pid" 2>/dev/null; fi
# The retained client wait hung after TERM. Bound only our own clients.
if kill -0 "$agent_pid" 2>/dev/null; then
  sleep 2; kill -KILL "$agent_pid" 2>/dev/null || true
fi
wait "$agent_pid" 2>/dev/null; agent_rc=$?
kill "$sampler_pid" 2>/dev/null || true
wait "$sampler_pid" 2>/dev/null || true
printf 'agent_rc=%s\n' "$agent_rc" > "$RUN_DIR/agent.rc"
flux run -N "$N" --tasks-per-node=1 env PYTHONPATH="$TREE/liveflow_shm/python:$PYP" "$LF_PY" "$TREE/liveflow_shm/python/tuolumne_postflight.py" --prefix "$prefix" > "$RUN_DIR/shm-postflight.jsonl" 2>&1
flux exec -r all bash -c '
  prefix=$1; rc=0
  for suffix in trace control optimizer_acks optimizer_plans.mbx optimizer_registry; do
    p=/dev/shm/$prefix.$suffix; [[ -e $p ]] && { unlink "$p" || rc=1; }; [[ ! -e $p ]] || rc=1
  done; printf "cleanup_host=%s prefix=%s rc=%s\n" "$(hostname)" "$prefix" "$rc"; exit "$rc"' _ "$prefix" > "$RUN_DIR/shm-cleanup.log" 2>&1
echo "cleanup_rc=$?" >> "$RUN_DIR/shm-cleanup.log"
echo "arm_rc=$train_rc" > "$RUN_DIR/arm.rc"
printf 'app_checkout=%s\napp_commit=%s\nreader=%s\nlean_records=1\noutput_root=%s\ndata=%s\n' "$APP_ROOT" "$(git -C "$APP_ROOT" rev-parse HEAD)" "${READER:-TFReader}" "$RUN_DIR" "$DATA" > "$RUN_DIR/tf-v410-config.txt"
exit "$train_rc"
