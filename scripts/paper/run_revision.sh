#!/usr/bin/env bash
# Single entry point for the server sweep and the former Mac experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONOPTIMIZE=0 PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  exec "${PYTHON_BIN:-python3}" scripts/paper/revision_server.py --help
fi

# Reuse the paired S2CAG environment on cn69. Never modify the system Python.
venv="${COMNETX_VENV:-.venv-s2cag}"
req=requirements/ieee-access-s2cag.txt
compatible() {
  "$1" -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 10), (3, 11)))' 2>/dev/null
}
if [[ ! -e "$venv" ]]; then
  for candidate in "${PYTHON_BIN:-}" python3.11 python3.10 python3; do
    if [[ -n "$candidate" ]] && compatible "$candidate"; then
      "$candidate" -m venv "$venv"
      break
    fi
  done
fi
py="$venv/bin/python"
if ! compatible "$py"; then
  echo "Need Python 3.10/3.11 with venv. Check $venv or specify PYTHON_BIN." >&2
  exit 1
fi
stamp="$venv/.s2cag-requirements.sha256"
sha="$("$py" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$req")"
if [[ ! -f "$stamp" ]] || [[ "$(cat "$stamp")" != "$sha" ]]; then
  "$py" -m pip install --disable-pip-version-check -r "$req"
  printf '%s\n' "$sha" > "$stamp"
fi
exec "$py" -u scripts/paper/revision_server.py "$@"
