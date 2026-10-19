#!/bin/bash
# Build pocketsign.pdf without touching the aux files VS Code's LaTeX Workshop uses: compile into a private
# folder, then move the finished PDF and SyncTeX file into place (the viewer refreshes on the change).
# A build running at the same time as VS Code's can no longer leave either one stuck. Usage: tools/build.sh
set -e; cd "$(dirname "$0")/.."; OUT=$(mktemp -d /tmp/pocketsign_build.XXXX)
run() { timeout 120 pdflatex -synctex=1 -interaction=nonstopmode -file-line-error -output-directory="$OUT" pocketsign.tex > "$OUT/run.log" 2>&1 || true; }
run; SRC="$PWD"; (cd "$OUT" && BIBINPUTS="$SRC:" BSTINPUTS="$SRC:" timeout 60 bibtex pocketsign > bib.log 2>&1 || true); run; run
grep -E "^\./.*:[0-9]+:|^!" "$OUT/pocketsign.log" | head -5 || true
[ -s "$OUT/pocketsign.pdf" ] || { echo "BUILD FAILED, see $OUT/pocketsign.log"; exit 1; }
echo "built: $(pdfinfo "$OUT/pocketsign.pdf" | grep Pages)"
cp -f "$OUT/pocketsign.log" /tmp/pocketsign_last_build.log; mv -f "$OUT/pocketsign.synctex.gz" pocketsign.synctex.gz; mv -f "$OUT/pocketsign.pdf" pocketsign.pdf; rm -rf "$OUT"
