#!/bin/bash
# Round 3b: first-piece output rows at initialization, all four languages. Waits for round 3.
set -x
R=/home/user/briahnloo/multilingual-tokenizer
S=/home/user/research/src
O=/home/user/research/results
L=/home/user/research/logs
until grep -q ROUND3_DONE $L/run_round3.log 2>/dev/null; do sleep 30; done
for lang in hye_Armn tel_Telu tam_Taml amh_Ethi; do
  python3 -I $S/segmentation_mass.py --repo $R --lang $lang --output-rows first --out $O/E11_mass_${lang}_firstpiece_init.json > $L/E11_$lang.log 2>&1
done
echo ROUND3B_DONE
