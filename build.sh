#!/usr/bin/env bash
set -euo pipefail

# Regenerate the stage-ordering figure (main Fig. 2) and the auxiliary numerical
# data referenced in the Supplemental Material. make_ordering_figure.py and
# minimal_three_state.py are fast; kl_optimization.py runs a multistart search
# and takes a few minutes. (simulate.py and reoptimize_studies.py regenerate the
# remaining figures and the long-study caches; see README.md.)
python3 make_ordering_figure.py
python3 minimal_three_state.py
python3 kl_optimization.py

mkdir -p build
if [[ -f main.tex && -f supplement.tex ]]; then
  for i in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex >"build/main_pass${i}.log"
  done
  for i in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build supplement.tex >"build/supp_pass${i}.log"
  done
  cp build/main.pdf main.pdf
  cp build/supplement.pdf supplement.pdf
  printf 'Built main.pdf and supplement.pdf\n'
else
  printf 'Manuscript sources are not present; regenerated code/data artifacts only.\n'
fi
