#!/bin/bash
# Round 4a: E13 hidden-state probe for the three existing Armenian arms.
set -x
R=/home/user/briahnloo/multilingual-tokenizer
cd /home/user/research
python3 -I src/hidden_probe.py --repo $R --out results/E13_probe_hye_init.json > logs/E13_init.log 2>&1
python3 -I src/hidden_probe.py --repo $R --rows rows_200.pt --out results/E13_probe_hye_tied_trained205k.json > logs/E13_tied.log 2>&1
python3 -I src/hidden_probe.py --repo $R --output-rows hewitt --rows rows_hye_untied_200.pt --out results/E13_probe_hye_untied_trained205k.json > logs/E13_untied.log 2>&1
echo ROUND4A_DONE
