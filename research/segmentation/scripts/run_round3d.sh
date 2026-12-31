#!/bin/bash
# Round 3d: Armenian untied (Hewitt) initialization with the round-3 script. Waits for round 3c.
set -x
R=/home/user/briahnloo/multilingual-tokenizer
until grep -q ROUND3C_DONE /home/user/research/logs/run_round3c.log 2>/dev/null; do sleep 30; done
python3 -I /home/user/research/src/segmentation_mass.py --repo $R --lang hye_Armn --output-rows hewitt --out /home/user/research/results/E10_mass_hye_Armn_untied_init.json > /home/user/research/logs/E10_hye_Armn.log 2>&1
echo ROUND3D_DONE
