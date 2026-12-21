#!/usr/bin/env bash
# Single entry point for the server sweep and the former Mac experiments.
set -euo pipefail

# Slurm runs a copy of this file from its spool. Use the checkout path
# captured at submission, never the location of the spooled script.
if [[ "${1:-}" == --slurm-worker ]]; then
  : "${SLURM_JOB_ID:?Run with --slurm from the login node}"
  root=$2 image=$3 commit=$4
  shift 4
  cd -- "$root"
  printf 'Slurm job %s on %s, image %s, commit %s\n' "$SLURM_JOB_ID" "$(hostname)" "$image" "$commit"
  exec srun --nodes=1 --ntasks=1 --gpus=1 \
    --container-image="$image" --container-mounts="$root:$root" --container-workdir="$root" \
    bash -c 'export COMNETX_EXPECTED_COMMIT="$1"; shift; exec bash scripts/paper/run_revision.sh "$@"' \
    bash "$commit" "$@"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ "${1:-}" == --slurm ]]; then
  shift
  node_args=(--nodes=1)
  if [[ "${1:-}" == --node ]]; then
    [[ "${2:-}" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || {
      echo "Use --slurm --node followed by one Slurm node name." >&2
      exit 2
    }
    node_args+=("--nodelist=$2")
    shift 2
  fi
  root=$PWD
  image="${COMNETX_IMAGE:-${root%/*}/enroot/comnetx_latest.sqsh}"
  [[ "$image" == /* && -r "$image" && -f "$image" ]] || {
    echo "Set COMNETX_IMAGE to the absolute path of a readable .sqsh image. Tried $image" >&2
    exit 1
  }
  commit=$(git rev-parse --verify HEAD)
  # The optional offline inputs are unpacked on the login node, before GPU allocation.
  archive=comnetx-revision-inputs.zip
  if [[ -f "$archive" ]]; then
    printf '%s  %s\n' 4f02b296b64ed415a46b528dd20b761f3de284fd0e1c7584e040d1b0ae7f7c03 "$archive" | sha256sum -c -
    unzip -nq "$archive"
    (cd output/revision-inputs && sha256sum -c SHA256SUMS >/dev/null)
    echo "Verified offline inputs."
  fi
  # Slurm assigns the visible GPU. Discard manual overrides from the login shell.
  unset CUDA_VISIBLE_DEVICES
  job=$(sbatch --parsable --job-name=comnetx-revision "${node_args[@]}" --ntasks=1 \
    --gpus=1 --cpus-per-task=4 --mem=32G --time=06:00:00 \
    --chdir="$root" --output="$root/revision-%j.log" \
    "$root/scripts/paper/run_revision.sh" --slurm-worker "$root" "$image" "$commit" "$@")
  job=${job%%;*}
  printf 'Submitted Slurm job %s\nsqueue -j %s\ntail -F revision-%s.log\n' "$job" "$job" "$job"
  exit 0
fi

export PYTHONOPTIMIZE=0 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "From a Slurm login node: bash scripts/paper/run_revision.sh --slurm [--node NAME] [options]"
  exec "${PYTHON_BIN:-python3}" scripts/paper/revision_server.py --help
fi

# Reuse the paired S2CAG environment. Never modify the system Python.
venv="${COMNETX_VENV:-.venv-s2cag}"
req=requirements/ieee-access-s2cag.txt
compatible() {
  "$1" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 10), (3, 11)))' 2>/dev/null
}
if [[ -n "${COMNETX_EXPECTED_COMMIT:-}" && -z "${COMNETX_VENV:-}" && -e "$venv" ]] &&
   ! compatible "$venv/bin/python"; then
  echo "Cannot run $venv/bin/python inside the image. Keeping it intact and using output/venv-revision." >&2
  venv=output/venv-revision
fi
if [[ ! -e "$venv" ]]; then
  for candidate in "${PYTHON_BIN:-}" python3.10 python3.11 python3 python; do
    if [[ -n "$candidate" ]] && compatible "$candidate"; then
      "$candidate" -m venv "$venv"
      break
    fi
  done
fi
py="$venv/bin/python"
if ! compatible "$py"; then
  echo "Cannot run Python 3.10/3.11 at $py on $(hostname)." >&2
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "On a Slurm login node use: bash scripts/paper/run_revision.sh --slurm" >&2
  else
    echo "Check the .sqsh image and the environment mount. Use PYTHON_BIN for a new venv." >&2
  fi
  exit 1
fi
printf 'Interpreter: %s (%s)\n' "$py" "$("$py" --version)"
stamp="$venv/.s2cag-requirements.sha256"
sha="$("$py" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$req")"
if [[ ! -f "$stamp" ]] || [[ "$(cat "$stamp")" != "$sha" ]]; then
  "$py" -m pip install --disable-pip-version-check -r "$req"
  printf '%s\n' "$sha" > "$stamp"
fi
exec "$py" -u scripts/paper/revision_server.py "$@"
