#!/bin/sh
# Checks that the files shared by the two packages are byte-identical:
# the specification, the message table, the conformance data, the example
# data and the sources of the user guide. The same script is in ATDC-py and in ATDC-r.
#
# usage: tools/check_sync.sh [path to the other repository]
#        (default: the sibling directory ATDC-r or ATDC-py)
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
if [ -f "$here/pyproject.toml" ]; then py=$here; r=${1:-$here/../ATDC-r}; else r=$here; py=${1:-$here/../ATDC-py}; fi
[ -d "$py/src/atdc" ] && [ -f "$r/DESCRIPTION" ] || { echo "cannot find both repositories ($py, $r)" >&2; exit 2; }
status=0
compare() {
  for f in "$1"/$3; do
    name=$(basename "$f")
    if ! cmp -s "$f" "$2/$name"; then echo "DIFFERENT: $name ($1 vs $2)"; status=1; fi
  done
  a=$(cd "$1" && ls $3 | sort | tr '\n' ' '); b=$(cd "$2" && ls $3 | sort | tr '\n' ' ')
  [ "$a" = "$b" ] || { echo "file lists differ in $1 and $2: [$a] vs [$b]"; status=1; }
}
compare "$py/src/atdc/spec" "$r/inst/spec" "*"
compare "$py/tests/conformance" "$r/tests/testthat/conformance" "*.json"
compare "$py/src/atdc/data" "$r/inst/extdata" "*.csv"
compare "$py/guide" "$r/guide" "*.md"
[ $status -eq 0 ] && echo "specification, messages, conformance data, example data and guide sources are identical"
exit $status
