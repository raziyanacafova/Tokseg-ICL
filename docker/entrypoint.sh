#!/usr/bin/env bash
# Commands:  all (default) | test | smoke | reproduce | bash
set -euo pipefail
cd /app 2>/dev/null || cd "$(dirname "$0")/.."
ROOT=$(pwd)
CHECK=/tmp/tokseg_check

banner() { printf '\n==================== %s ====================\n' "$1"; }

unpack_runs() {
  # result files that were zipped to stay under GitHub's upload limit
  for z in runs/*.zip; do
    [ -e "$z" ] || continue
    python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('runs')" "$z"
  done
}

run_tests() {
  banner "1/2 unit tests and end-to-end smoke test"
  python -m pytest -q tests
  python scripts/smoke_test.py
  rm -rf smoke_out
}

reproduce() {
  banner "2/2 recompute statistics, tables and figures from runs/"
  unpack_runs
  for pat in behavioral ablation_nospace taskvec; do
    if ! ls runs/${pat}_*.jsonl >/dev/null 2>&1; then
      echo "ERROR: no runs/${pat}_*.jsonl files found. Upload the result files from Google Drive (MyDrive/tokseg/runs) into the runs/ folder of the repository." >&2
      exit 1
    fi
  done
  rm -rf "$CHECK" && mkdir -p "$CHECK"
  python -m tokseg.analysis --behavioral runs/behavioral_*.jsonl --task_vectors runs/taskvec_*.jsonl \
         --out "$CHECK/main" --margin 0.02 --boot 5000
  python -m tokseg.analysis --behavioral runs/ablation_nospace_*.jsonl --out "$CHECK/ablation_nospace" --boot 5000
  python docker/compare_results.py "$CHECK" results
  python paper/scripts/make_tables.py
  python paper/scripts/make_figures.py
  if [ -d /app/output ]; then
    mkdir -p /app/output/results /app/output/paper
    cp -r "$CHECK"/* /app/output/results/
    cp -r paper/figures paper/tables /app/output/paper/
    echo "outputs copied to ./output"
  fi
}

case "${1:-all}" in
  all)       run_tests; reproduce; banner "DONE: all checks passed" ;;
  test)      run_tests ;;
  smoke)     python scripts/smoke_test.py ;;
  reproduce) reproduce ;;
  bash)      exec bash ;;
  *)         echo "unknown command '$1' (use: all | test | smoke | reproduce | bash)"; exit 2 ;;
esac
