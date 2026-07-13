#!/usr/bin/env bash
# Reproduce the package-native main experiments reported in the paper.
#
# All jobs run sequentially on one physical GPU so wall-clock comparisons use
# the same hardware.  External norm-DNN baselines, the Julia EARCG workflow,
# and the dense resource-table ablations are outside this launcher.

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
GPU_INDEX="${GPU_INDEX:-0}"
OUTPUT_DIR=""
DRY_RUN=0
GENERATE_FIGURES=1

usage() {
  cat <<'EOF'
Usage: bash scripts/run_main_experiments.sh [options]

Options:
  --python PATH       Python executable (default: PYTHON_BIN, python3, or python)
  --gpu INDEX         Physical GPU index (default: GPU_INDEX or 0)
  --output-dir PATH   New result directory (default: runs/main_experiments_<timestamp>)
  --skip-figures      Run experiments and summaries without rendering figures
  --dry-run           Validate configs and print the experiment plan only
  -h, --help          Show this help message
EOF
}

require_value() {
  if [[ $# -lt 2 || -z "$2" ]]; then
    printf 'Option %s requires a value.\n' "$1" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      require_value "$@"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --gpu)
      require_value "$@"
      GPU_INDEX="$2"
      shift 2
      ;;
    --output-dir)
      require_value "$@"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --skip-figures)
      GENERATE_FIGURES=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$GPU_INDEX" =~ ^[0-9]+$ ]]; then
  printf 'GPU index must be a nonnegative integer; got %s.\n' "$GPU_INDEX" >&2
  exit 2
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    printf 'Python was not found. Activate the project environment or pass --python.\n' >&2
    exit 2
  fi
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)' \
  >/dev/null 2>&1; then
  printf 'The selected interpreter is not Python 3.9 or newer: %s\n' "$PYTHON_BIN" >&2
  exit 2
fi

declare -A CONFIG EXPECTED_METHOD
CONFIG[2d_lattice_sobolev]="configs/2d_lattice_sobolev.yaml"
EXPECTED_METHOD[2d_lattice_sobolev]="ngd"
CONFIG[2d_lattice_adam]="configs/2d_lattice_adam.yaml"
EXPECTED_METHOD[2d_lattice_adam]="adam"
CONFIG[2d_lattice_l2]="configs/2d_lattice_l2.yaml"
EXPECTED_METHOD[2d_lattice_l2]="ngd"
CONFIG[2d_harmonic_beta_sobolev]="configs/2d_harmonic_beta_sobolev.yaml"
EXPECTED_METHOD[2d_harmonic_beta_sobolev]="ngd"
CONFIG[2d_harmonic_beta_l2]="configs/2d_harmonic_beta_l2.yaml"
EXPECTED_METHOD[2d_harmonic_beta_l2]="ngd"
CONFIG[3d_lattice_sobolev]="configs/3d_lattice_sobolev.yaml"
EXPECTED_METHOD[3d_lattice_sobolev]="ngd"
CONFIG[3d_lattice_grid_sobolev]="configs/3d_lattice_grid_sobolev.yaml"
EXPECTED_METHOD[3d_lattice_grid_sobolev]="ngd"
for dim in 4 5 6 7 8; do
  name="d${dim}_sobolev_nofff"
  CONFIG[$name]="configs/${name}.yaml"
  EXPECTED_METHOD[$name]="ngd"
done

EXPERIMENTS=(
  2d_lattice_sobolev
  2d_lattice_adam
  2d_lattice_l2
  2d_harmonic_beta_sobolev
  2d_harmonic_beta_l2
  3d_lattice_sobolev
  3d_lattice_grid_sobolev
  d4_sobolev_nofff
  d5_sobolev_nofff
  d6_sobolev_nofff
  d7_sobolev_nofff
  d8_sobolev_nofff
)

CONFIG_VALIDATION_ARGS=()
for name in "${EXPERIMENTS[@]}"; do
  config="${CONFIG[$name]}"
  if [[ ! -f "$config" ]]; then
    printf 'Missing experiment configuration: %s\n' "$config" >&2
    exit 2
  fi
  CONFIG_VALIDATION_ARGS+=("$config" "${EXPECTED_METHOD[$name]}")
done

if ! "$PYTHON_BIN" -c '
import sys
from gpe_ngd.config import load_config
arguments = sys.argv[1:]
for index in range(0, len(arguments), 2):
    path, expected_method = arguments[index:index + 2]
    config = load_config(path)
    actual_method = config.optimizer.method.strip().lower()
    if actual_method != expected_method:
        raise SystemExit(
            f"{path}: optimizer method is {actual_method!r}; "
            f"expected {expected_method!r}"
        )
' "${CONFIG_VALIDATION_ARGS[@]}"; then
  printf 'Experiment configuration validation failed.\n' >&2
  exit 2
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  RUN_ROOT="$ROOT/runs/main_experiments_$(date +%Y%m%d_%H%M%S)"
elif [[ "$OUTPUT_DIR" = /* ]]; then
  RUN_ROOT="$OUTPUT_DIR"
else
  RUN_ROOT="$ROOT/$OUTPUT_DIR"
fi

printf 'Experiment plan (%s runs, sequential execution):\n' "${#EXPERIMENTS[@]}"
for name in "${EXPERIMENTS[@]}"; do
  printf '  %-30s %s\n' "$name" "${CONFIG[$name]}"
done
printf 'Output directory: %s\n' "$RUN_ROOT"
printf 'Python: %s\n' "$PYTHON_BIN"
printf 'Physical GPU: %s\n' "$GPU_INDEX"

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'Dry run complete; no output directory was created.\n'
  exit 0
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf 'nvidia-smi is required for the released experiment sizes.\n' >&2
  exit 2
fi
if ! nvidia-smi -i "$GPU_INDEX" --query-gpu=index --format=csv,noheader,nounits \
  >/dev/null 2>&1; then
  printf 'Physical GPU %s is not available.\n' "$GPU_INDEX" >&2
  exit 2
fi

GPU_UUID="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader,nounits)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
if ! "$PYTHON_BIN" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' \
  >/dev/null 2>&1; then
  printf 'The selected Python environment does not provide CUDA-enabled PyTorch.\n' >&2
  exit 2
fi

if [[ -e "$RUN_ROOT" ]]; then
  printf 'Output directory already exists; refusing to overwrite it: %s\n' "$RUN_ROOT" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/logs" "$ROOT/.cache" "$ROOT/.tmp" "$ROOT/.matplotlib-cache"
export XDG_CACHE_HOME="$ROOT/.cache"
export TMPDIR="$ROOT/.tmp"
export MPLCONFIGDIR="$ROOT/.matplotlib-cache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec > >(tee "$RUN_ROOT/runner.log") 2>&1

"$PYTHON_BIN" -c '
import platform, sys, torch
print("Python", sys.version.replace("\n", " "))
print("Platform", platform.platform())
print("PyTorch", torch.__version__)
print("CUDA runtime", torch.version.cuda)
print("CUDA device", torch.cuda.get_device_name(0))
' | tee "$RUN_ROOT/environment.txt"
nvidia-smi -i "$GPU_INDEX" \
  --query-gpu=index,name,uuid,driver_version,memory.total \
  --format=csv,noheader | tee -a "$RUN_ROOT/environment.txt"

printf '%s\n' "${EXPERIMENTS[@]}" > "$RUN_ROOT/jobs.txt"
if command -v git >/dev/null 2>&1; then
  git rev-parse HEAD > "$RUN_ROOT/source_revision.txt" 2>/dev/null || true
  git status --short > "$RUN_ROOT/working_tree_status.txt" 2>/dev/null || true
fi
if command -v sha256sum >/dev/null 2>&1; then
  find configs data gpe_ngd scripts -type f \
    ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 \
    | sort -z \
    | xargs -0 sha256sum > "$RUN_ROOT/source_sha256.txt"
fi

run_one() {
  local name="$1"
  local config="${CONFIG[$name]}"
  local expected="${EXPECTED_METHOD[$name]}"
  local out="$RUN_ROOT/$name"
  local log_path="$RUN_ROOT/logs/${name}.log"
  local rc required configured_method

  printf '[%s] starting on physical GPU %s\n' "$name" "$GPU_INDEX"
  set +e
  "$PYTHON_BIN" -m gpe_ngd train \
    --config "$config" \
    --output-dir "$out" \
    2>&1 | tee "$log_path"
  rc=${PIPESTATUS[0]}
  set -e

  mkdir -p "$out"
  mv "$log_path" "$out/train.log"
  printf '%s\n' "$rc" > "$out/exit_code.txt"
  if [[ "$rc" -ne 0 ]]; then
    printf '[%s] training failed with exit code %s\n' "$name" "$rc" >&2
    return "$rc"
  fi

  for required in config.yaml metrics.jsonl best_model.pt final_summary.json final_walkers.pt; do
    if [[ ! -s "$out/$required" ]]; then
      printf '[%s] missing or empty artifact: %s\n' "$name" "$required" >&2
      return 3
    fi
  done
  case "$name" in
    3d_lattice_sobolev|d[4-8]_sobolev_nofff)
      if [[ ! -s "$out/final_adis_samples.pt" ]]; then
        printf '[%s] missing final ADIS samples\n' "$name" >&2
        return 3
      fi
      ;;
  esac

  configured_method="$("$PYTHON_BIN" -c '
import sys, yaml
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    config = yaml.safe_load(handle) or {}
print(str((config.get("optimizer") or {}).get("method", "ngd")).strip().lower())
' "$out/config.yaml")"
  if [[ "$configured_method" != "$expected" ]]; then
    printf '[%s] optimizer is %s; expected %s\n' \
      "$name" "$configured_method" "$expected" >&2
    return 4
  fi
  if grep -Eq 'NGD step failed|Falling back to gradient step' "$out/train.log"; then
    printf '[%s] rejected an invalid optimizer fallback\n' "$name" >&2
    return 5
  fi
  printf '[%s] completed and validated\n' "$name"
}

for name in "${EXPERIMENTS[@]}"; do
  if ! run_one "$name"; then
    printf 'Experiment suite stopped after failure in %s.\n' "$name" >&2
    exit 1
  fi
done
rmdir "$RUN_ROOT/logs"

printf 'All %s training jobs passed. Building summaries.\n' "${#EXPERIMENTS[@]}"
"$PYTHON_BIN" scripts/summarize_main_experiments.py \
  --runs-root "$RUN_ROOT" \
  --output-dir "$RUN_ROOT/summary"

if [[ "$GENERATE_FIGURES" -eq 1 ]]; then
  "$PYTHON_BIN" scripts/generate_main_figures.py \
    --runs-root "$RUN_ROOT" \
    --output-dir "$RUN_ROOT/figures"
fi

printf 'Main experiment suite completed successfully.\n'
printf 'Results: %s\n' "$RUN_ROOT"
printf 'Summary: %s\n' "$RUN_ROOT/summary"
if [[ "$GENERATE_FIGURES" -eq 1 ]]; then
  printf 'Figures: %s\n' "$RUN_ROOT/figures"
fi
