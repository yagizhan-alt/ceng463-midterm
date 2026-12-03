#!/usr/bin/env bash
# Reproduces every table and figure of the report, then compiles the PDF.
# Usage:  bash run_all.sh          (about 25 minutes on 4 CPU cores)
set -euo pipefail
cd "$(dirname "$0")/src"
export PYTHONHASHSEED=0
for s in q1_data q2_classification q3_regression q4_trees q5_selection make_report_tables; do
  echo "=== running $s.py ==="
  python "$s.py" > "../results/logs_$s.txt" 2>&1
done
cd ../report
if command -v latexmk >/dev/null; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex > /dev/null && \
  latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex > /dev/null && echo "report/report.pdf and report/supplementary.pdf rebuilt"
else
  echo "latexmk not found: compile report/report.tex and report/supplementary.tex with any LaTeX distribution (or Overleaf)"
fi
