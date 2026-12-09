#!/bin/sh
# Runs the same two analyses with the Python package and with the R package
# and compares the exported report files. With every row a vertex there is
# nothing random in the fit, so the tables must be byte-identical; the
# Methods paragraph must be identical up to the name of the language.
# The same script is in ATDC-py and in ATDC-r.
#
# usage: tools/cross_language.sh [python [Rscript]]
#        (both packages must be installed for the interpreters given)
set -eu
PY=${1:-python}
RS=${2:-Rscript}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cd "$out"
MPLBACKEND=Agg "$PY" - <<PYEOF
from atdc import ATDC, load_example
ATDC(random_state=0).fit(load_example()).report("py_hierarchy")
ATDC(random_state=0, pca="mle").fit(load_example("noisy")).report("py_noisy")
ATDC(random_state=0, pca="manual", n_components=3, standardize=True, threshold=1.0).fit(load_example("noisy")).report("py_manual")
ATDC(random_state=0, n_clusters=2, n_neighbors=50, dim="ambient").fit(load_example()).report("py_two")
PYEOF
"$RS" -e '
suppressMessages(library(atdc))
invisible(report(atdc(load_example(), seed = 0), "r_hierarchy"))
invisible(report(atdc(load_example("noisy"), seed = 0, pca = "mle"), "r_noisy"))
invisible(report(atdc(load_example("noisy"), seed = 0, pca = "manual", n_components = 3, standardize = TRUE, threshold = 1), "r_manual"))
invisible(report(atdc(load_example(), seed = 0, n_clusters = 2, n_neighbors = 50, dim = "ambient"), "r_two"))
'
status=0
for case in hierarchy noisy manual two; do
  for f in py_$case/*.csv; do
    name=$(basename "$f")
    if cmp -s "$f" "r_$case/$name"; then echo "identical  $case/$name"; else echo "DIFFERENT  $case/$name"; status=1; fi
  done
  sed 's/ for Python / for LANGUAGE /' "py_$case/methods.md" > a.txt
  sed 's/ for R / for LANGUAGE /' "r_$case/methods.md" > b.txt
  if cmp -s a.txt b.txt; then echo "identical  $case/methods.md (up to the language)"; else echo "DIFFERENT  $case/methods.md"; status=1; fi
  [ "$(ls py_$case | sort | tr '\n' ' ')" = "$(ls r_$case | sort | tr '\n' ' ')" ] || { echo "DIFFERENT  file lists of $case"; status=1; }
done
exit $status
