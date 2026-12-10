#!/usr/bin/env bash
# Launch an isolated cell, then run the requested matched comparison groups.
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/suction_env.sh"
suction_source_install
if (( $# < 2 )); then
  echo "Usage: $0 <study budget.json> <new results directory> [benchmark options]" >&2
  exit 2
fi
budget=$1
out=$(realpath -m "$2")
shift 2
mkdir -p "$out"
until_time=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["deadline"])' "$budget")
export OPENBLAS_NUM_THREADS="${SUCTION_BLAS_THREADS:-1}" OMP_NUM_THREADS="${SUCTION_OMP_THREADS:-1}"
export ROS_LOG_DIR="$out/ros"
phase=()
if [[ "${SUCTION_PHASE12_ROBUST:-false}" == "true" ]]; then
  phase=(phase12_robust:=true)
fi
setsid "$suction_tools_dir/run_gazebo.sh" "${phase[@]}" >"$out/cell.log" 2>&1 &
cell=$!
cleanup() {
  if kill -0 "$cell" 2>/dev/null; then
    kill -INT -- "-$cell" 2>/dev/null || true
    for _ in {1..16}; do
      kill -0 "$cell" 2>/dev/null || break
      sleep .5
    done
    kill -TERM -- "-$cell" 2>/dev/null || true
  fi
  wait "$cell" || true
}
trap cleanup EXIT
for _ in {1..45}; do
  if rg -q 'Both cell controllers are active' "$out/cell.log"; then break; fi
  kill -0 "$cell"
  sleep 1
done
python3 "$suction_tools_dir/benchmark_phase12.py" "$out" --deadline "$until_time" "$@"
