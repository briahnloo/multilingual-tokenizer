#!/bin/bash
# Round 4d: E16, Linder-style second stage. Distilled input rows frozen; new output rows trained by
# language-model loss on the same 205K-token budget as E05/E07. Then score it.
set -ex
R=/home/user/briahnloo/multilingual-tokenizer
cd /home/user/research
while ! grep -q ROUND4C_DONE logs/run_round4c.log; do sleep 60; done
python3 -I src/train_newrows.py --repo $R --output-rows hewitt --init-rows rows_hye_distilled_200.pt --train output --steps 200 --out rows_hye_distilled_then_output_200.pt > logs/E16_train.log 2>&1
cp rows_hye_distilled_then_output_200.json results/E16_train_distilled_then_output_config.json
python3 -I src/segmentation_mass.py --repo $R --output-rows hewitt --rows rows_hye_distilled_then_output_200.pt --passages 120 --out results/E16_mass_hye_distilled_then_output_120p.json > logs/E16_mass.log 2>&1
python3 -I src/belebele_letter.py --repo $R --arm hewitt --rows rows_hye_distilled_then_output_200.pt --out results/E16_letter_hye_distilled_then_output.json > logs/E16_letter.log 2>&1
echo ROUND4D_DONE
