#!/bin/bash
# Round 3 measurements, run after E05 training. Sequential: one 0.6B pair fits in memory at a time.
set -x
R=/home/user/briahnloo/multilingual-tokenizer
S=/home/user/research/src
O=/home/user/research/results
L=/home/user/research/logs
while pgrep -f train_newrows.py >/dev/null; do sleep 20; done
python3 -I $S/segmentation_mass.py --repo $R --lang hye_Armn --output-rows hewitt --rows /home/user/research/rows_hye_untied_200.pt --out $O/E06_mass_hye_untied_trained205k.json > $L/E06.log 2>&1
python3 -I $S/segmentation_mass.py --repo $R --lang hye_Armn --output-rows tied --rows /home/user/research/rows_200.pt --out $O/E07_mass_hye_tied_trained205k_v2.json > $L/E07.log 2>&1
python3 -I $S/segmentation_mass.py --repo $R --lang hye_Armn --output-rows tied --out $O/E08_mass_hye_tied_init_v2.json > $L/E08.log 2>&1
for lang in tel_Telu tam_Taml amh_Ethi; do
  python3 -I $S/segmentation_mass.py --repo $R --lang $lang --output-rows tied --out $O/E09_mass_${lang}_tied_init.json > $L/E09_$lang.log 2>&1
  python3 -I $S/segmentation_mass.py --repo $R --lang $lang --output-rows hewitt --out $O/E10_mass_${lang}_untied_init.json > $L/E10_$lang.log 2>&1
done
echo ROUND3_DONE
