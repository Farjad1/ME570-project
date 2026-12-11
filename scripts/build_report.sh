#!/bin/bash
# Build final-report.pdf (xelatex, figures kept in place via scripts/report_header.tex) and final-report.docx.
set -e
cd "$(dirname "$0")/.."
pandoc final-report.md -o final-report.pdf --pdf-engine=xelatex --resource-path=. \
  -H scripts/report_header.tex -V mainfont="Georgia" -V geometry:margin=2cm \
  -V fontsize=10pt -V documentclass=extarticle -V colorlinks=true
pandoc final-report.md -f markdown -t docx --resource-path=. -o final-report.docx
echo "built final-report.pdf and final-report.docx"
