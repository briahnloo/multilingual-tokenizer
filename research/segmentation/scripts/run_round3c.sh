#!/bin/bash
# Round 3c: answer-letter Belebele (Armenian, first 200 questions). Waits for round 3b.
set -x
R=/home/user/briahnloo/multilingual-tokenizer
S=/home/user/research/src
O=/home/user/research/results
L=/home/user/research/logs
until grep -q ROUND3B_DONE $L/run_round3b.log 2>/dev/null; do sleep 30; done
python3 -I $S/belebele_letter.py --repo $R --arm stock --out $O/E12_letter_hye_stock.json > $L/E12_stock.log 2>&1
python3 -I $S/belebele_letter.py --repo $R --arm tied --rows /home/user/research/rows_200.pt --out $O/E12_letter_hye_tied_trained205k.json > $L/E12_tied.log 2>&1
python3 -I $S/belebele_letter.py --repo $R --arm hewitt --rows /home/user/research/rows_hye_untied_200.pt --out $O/E12_letter_hye_untied_trained205k.json > $L/E12_untied.log 2>&1
echo ROUND3C_DONE
