#!/bin/bash
# Round 5 (paper revision): E17 answer-letter Belebele on all 900 Armenian questions for the four main arms;
# E18 a data replicate (FineWeb-2 stream from document 20,000) of tied training and of distillation + output rows.
set -ex
R=/home/user/briahnloo/multilingual-tokenizer
cd /home/user/research
L="python3 -I src/belebele_letter.py --repo $R --questions 900"
$L --arm stock --out results/E17_letter900_hye_stock.json > logs/E17_stock.log 2>&1
$L --arm tied --rows rows_200.pt --out results/E17_letter900_hye_tied_trained205k.json > logs/E17_tied.log 2>&1
$L --arm hewitt --rows rows_hye_untied_200.pt --out results/E17_letter900_hye_untied_trained205k.json > logs/E17_untied.log 2>&1
$L --arm hewitt --rows rows_hye_distilled_200.pt --out results/E17_letter900_hye_distilled.json > logs/E17_distilled.log 2>&1
echo E17_DONE
python3 -I src/train_newrows.py --repo $R --output-rows tied --skip-docs 20000 --out rows_hye_tied_200_rep2.pt > logs/E18_train_tied_rep2.log 2>&1
python3 -I src/distill_inputrows.py --repo $R --skip-docs 20000 --out rows_hye_distilled_200_rep2.pt > logs/E18_train_distilled_rep2.log 2>&1
cp rows_hye_tied_200_rep2.json results/E18_train_tied_rep2_config.json
cp rows_hye_distilled_200_rep2.json results/E18_train_distilled_rep2_config.json
$L --arm tied --rows rows_hye_tied_200_rep2.pt --out results/E18_letter900_hye_tied_rep2.json > logs/E18_letter_tied.log 2>&1
$L --arm hewitt --rows rows_hye_distilled_200_rep2.pt --out results/E18_letter900_hye_distilled_rep2.json > logs/E18_letter_distilled.log 2>&1
python3 -I src/hidden_probe.py --repo $R --rows rows_hye_tied_200_rep2.pt --out results/E18_probe_hye_tied_rep2.json > logs/E18_probe_tied.log 2>&1
python3 -I src/hidden_probe.py --repo $R --output-rows hewitt --rows rows_hye_distilled_200_rep2.pt --out results/E18_probe_hye_distilled_rep2.json > logs/E18_probe_distilled.log 2>&1
echo ROUND5_DONE
