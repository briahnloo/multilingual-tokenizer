#!/bin/bash
# Round 4b: E14 distilled input rows, then measure them; then 120-passage reruns with per-passage NLL (E15).
set -ex
R=/home/user/briahnloo/multilingual-tokenizer
cd /home/user/research
while ! grep -q ROUND4A_DONE logs/run_round4a.log; do sleep 30; done
export HF_HUB_DISABLE_TELEMETRY=1
python3 -I src/distill_inputrows.py --repo $R --steps 2 --batch 2 --out /tmp/distill_smoke.pt > logs/E14_smoke.log 2>&1
python3 -I src/distill_inputrows.py --repo $R --steps 200 --batch 4 --out rows_hye_distilled_200.pt > logs/E14_train.log 2>&1
cp rows_hye_distilled_200.json results/E14_train_distilled_config.json
python3 -I src/belebele_letter.py --repo $R --arm hewitt --rows rows_hye_distilled_200.pt --out results/E14_letter_hye_distilled.json > logs/E14_letter.log 2>&1
python3 -I src/hidden_probe.py --repo $R --output-rows hewitt --rows rows_hye_distilled_200.pt --out results/E14_probe_hye_distilled.json > logs/E14_probe.log 2>&1
python3 -I src/segmentation_mass.py --repo $R --output-rows hewitt --rows rows_hye_distilled_200.pt --passages 120 --out results/E15_mass_hye_distilled_120p.json > logs/E15_distilled.log 2>&1
echo ROUND4B_MAIN_DONE
python3 -I src/segmentation_mass.py --repo $R --output-rows tied --passages 120 --out results/E15_mass_hye_tied_init_120p.json > logs/E15_tied_init.log 2>&1
python3 -I src/segmentation_mass.py --repo $R --output-rows tied --rows rows_200.pt --passages 120 --out results/E15_mass_hye_tied_trained205k_120p.json > logs/E15_tied_trained.log 2>&1
python3 -I src/segmentation_mass.py --repo $R --output-rows hewitt --rows rows_hye_untied_200.pt --passages 120 --out results/E15_mass_hye_untied_trained205k_120p.json > logs/E15_untied_trained.log 2>&1
echo ROUND4B_DONE
