#!/usr/bin/env bash
# Submit all maintenance experiments. Slurm runs a spooled copy outside the checkout.
set -euo pipefail

if [[ "${1:-}" == --slurm-worker ]]; then
  : "${SLURM_JOB_ID:?Submit this script from the Slurm login node}"
  root=$2 image=$3 commit=$4
  shift 4
  cd -- "$root"
  printf 'Slurm job %s on %s, image %s, commit %s\n' "$SLURM_JOB_ID" "$(hostname)" "$image" "$commit"
  mounts="$root:$root"
  datasets="${root%/*}/datasets"
  if [[ -d "$datasets" ]]; then
    mounts+=",$datasets:$datasets:ro"
  fi
  # Keep Slurm's CUDA_VISIBLE_DEVICES inside the job. Set the expected
  # revision in the container even when the image overrides environment variables.
  exec srun --nodes=1 --ntasks=1 --gpus=1 \
    --container-image="$image" --container-mounts="$mounts" --container-workdir="$root" \
    bash -c 'export COMNETX_EXPECTED_COMMIT="$1"; shift; unset PYTHON_BIN
             exec bash scripts/paper/run_maintenance.sh --local "$@"' \
    bash "$commit" "$@"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root=$PWD
runner=scripts/paper/maintenance.py
mode=slurm
node=cn36
case "${1:-}" in
  --slurm) shift ;;
  --local) mode=local; shift ;;
esac
if [[ "${1:-}" == --node ]]; then
  [[ "$mode" == slurm && "${2:-}" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || {
    echo "Use --node followed by one Slurm node name." >&2
    exit 2
  }
  node=$2
  shift 2
fi

# These options use only the standard library and never submit a Slurm job.
for arg in "$@"; do
  case "$arg" in
    --help|-h)
      echo 'Usage: bash scripts/paper/run_maintenance.sh [--slurm [--node NAME] | --local] [options]'
      echo 'Defaults: Slurm on cn36, 1 GPU, 4 CPUs, 128G RAM, COMNETX_TIME=24:00:00.'
      exec "${PYTHON_BIN:-python3}" "$runner" --help ;;
    --plan|--check-inputs) exec "${PYTHON_BIN:-python3}" "$runner" "$@" ;;
  esac
done

if [[ "$mode" == local ]]; then
  export PYTHONOPTIMIZE=0 PYTHONNOUSERSITE=1
  unset PYTHONPATH PYTHONHOME
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    exec "$PYTHON_BIN" -u "$runner" "$@"
  fi
  for py in .venv-s2cag/bin/python output/venv-revision/bin/python; do
    if [[ -x "$py" ]] && "$py" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 10), (3, 11)))' 2>/dev/null; then
      printf 'Interpreter: %s (%s)\n' "$py" "$("$py" --version)"
      exec "$py" -u "$runner" "$@"
    fi
  done
  echo 'No working .venv-s2cag or output/venv-revision. For a local run set PYTHON_BIN.' >&2
  exit 1
fi

image="${COMNETX_IMAGE:-${root%/*}/enroot/comnetx_latest.sqsh}"
[[ "$image" == /* && -r "$image" && -f "$image" ]] || {
  echo "Set COMNETX_IMAGE to the absolute path of a readable .sqsh image. Tried $image" >&2
  exit 1
}
commit=$(git rev-parse --verify HEAD)
git diff --quiet HEAD -- src scripts/paper baselines/S2CAG/src datasets-info/json requirements/ieee-access-s2cag.txt || {
  echo 'Measurement sources have local edits. Use a clean checkout of the requested commit.' >&2
  exit 1
}

# Extract the three required SNAP inputs only. Preserve any existing files.
for name in com-youtube.ungraph.txt.gz sx-mathoverflow.txt.gz sx-askubuntu.txt.gz; do
  target="output/revision-inputs/snap/$name"
  for archive in comnetx-snap.zip comnetx-revision-inputs.zip; do
    [[ ! -e "$target" ]] || break
    if [[ -f "$archive" ]] && unzip -tq "$archive" "$target" >/dev/null 2>&1; then
      unzip -nq "$archive" "$target"
    fi
  done
done
if [[ -f comnetx-maintenance-inputs.zip ]]; then
  # Optional offline fallback for the six source graphs. Never replace existing inputs.
  for file in dyn_{acm,citeseer,cora,pubmed}/{dynamic,feat} \
              dyn_pubmed/{dynamic10,feat10} {arxivmath,patent}/{graph,label}; do
    dir=${file%/*}
    case ${file#*/} in
      graph) name="${dir}_coo_adj-1000_batches.joblib" ;;
      label) name="${dir}_label.npy" ;;
      dynamic10|feat10) kind=${file#*/}; name="${kind%10}_pubmed-10_batches.npz" ;;
      *) name="${file#*/}_${dir#dyn_}-1000_batches.npz" ;;
    esac
    target="output/revision-inputs/$dir/$name"
    [[ -e "$target" ]] || unzip -nq comnetx-maintenance-inputs.zip "$target"
  done
fi

if command -v python3 >/dev/null && python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))'; then
  echo 'Checking inputs. Missing datasets do not block runs on the available graphs.'
  python3 "$runner" --check-inputs "$@"
else
  echo 'Login node lacks Python 3.9+. Input availability will be checked in the container.' >&2
fi

# Manual settings from the login session must not override the allocated GPU.
unset CUDA_VISIBLE_DEVICES
job=$(sbatch --parsable --job-name=comnetx-maint --nodes=1 --nodelist="$node" --ntasks=1 \
  --gpus=1 --cpus-per-task=4 --mem=128G --time="${COMNETX_TIME:-24:00:00}" \
  --chdir="$root" --output="$root/maintenance-%j.log" \
  "$root/scripts/paper/run_maintenance.sh" --slurm-worker "$root" "$image" "$commit" "$@")
job=${job%%;*}
printf 'Submitted Slurm job %s\nsqueue -j %s\ntail -F maintenance-%s.log\n' "$job" "$job" "$job"
