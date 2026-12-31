#!/bin/bash
# Regenerate tables and figures from ../results, then build main.pdf.
set -e
cd "$(dirname "$0")"
python3 -I scripts/make_tables.py
python3 -I ../src/make_figures.py --paper
cp ../figures/paper/fig1_init_cost.pdf ../figures/paper/fig3_distill_kl.pdf ../figures/paper/fig4_loss_vs_belebele.pdf figures/
latexmk -pdf -interaction=nonstopmode main.tex
