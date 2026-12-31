# Segmentation and output-row study (bloo's research thread)

Follow-up analysis to *Fewer Tokens, Same Loss* (NAACL 2027 SRW draft). It asks why an extended
Qwen3-0.6B that ties the original vocabulary on bits per byte still loses Belebele points, and
whether how new tokens' **output** rows are set explains part of it.

Everything here runs on CPU (4 cores, 16 GB) against the team code in this repository, unchanged:
the extended tokenizers are rebuilt from the committed `merges.json` files with
`tokpremium.vocab.continue_bpe.extend`, and new input rows use the repo's mean-of-pieces rule.

## Questions

1. **Absorption.** Qwen3-0.6B ties input and output embeddings, so a mean-of-pieces input row is
   also the new token's output row. Where does next-token probability go at initialization?
2. **Separate output rows.** If new tokens get their own output rows (mean of all original output
   rows, after Hewitt 2021), does the model keep what stock knows?
3. **Fair loss.** Every new token splits exactly into original tokens, so the original segmentation is
   also a valid path. How much does scoring only the canonical path change bits per byte?
4. **Scoring artifacts.** Do extended models pick Belebele answers by length, and does an
   answer-letter format remove the tokenizer from the score?
5. **Input side.** Where, layer by layer, does the extended model stop reading text the way stock
   does, and can new input rows be trained to make it read like stock again?

## Findings so far (see `results/SUMMARY.md` for every number)

- **Tied mean initialization damages the model before training, in every language tested.** On the
  best available segmentation it is worse than stock by +0.48 bpb (Armenian), +0.28 (Amharic),
  +0.26 (Tamil) and +0.16 (Telugu); 72–97% of misplaced next-token probability sits on new tokens.
- **Separate output rows set to the mean of all original output rows (Hewitt 2021) remove that cost
  exactly**: the original-path score equals stock to three decimals in all four languages.
  Copying each new token's first-piece output row (Linder 2025) is worse than tied (+0.28 to +0.56).
- **Scoring rule can reverse a comparison.** After the same 205K-token Stage 1, tied beats untied on the
  canonical path (1.470 vs 1.577 bpb) but loses on the two-path bound (1.467 vs 1.352).
- **The Belebele drop is an input-side problem that new-row training does not fix.** After a new token,
  extended models' top prediction over original tokens matches stock's only 26–29% of the time, and
  ordinary Stage 1 training moves them further from stock (E13). On all 900 Armenian questions scored by
  answer letter and corrected for letter prior (E17), stock keeps 30.8% while tied, untied and distilled
  models are at chance (26.3%, 25.6%, 26.3%; McNemar p = 0.01–0.04 vs stock).
- **Distillation restores local predictions, not comprehension.** Training only new input rows to match
  stock's next-token distribution (Linder 2025's KL step) raises agreement to 67% (E14), but its
  bias-corrected Belebele score equals the other arms'. (A 200-question, uncorrected version suggested a
  gain; it was mostly a weaker preference for answer D.) With output rows trained afterwards (E16) it
  costs +0.021 bpb canonical and +0.035 two-path against joint untied training.
- **The scoring-rule reversal holds on 120 passages** (E15, 95% bootstrap intervals do not overlap).
- **Extended models choose cloze answers by length more** (team's 900-question files): 51–69% pick the
  fewest-token option against 41–45% for original-vocabulary models; adjusting for length does not
  close the gap.

## Layout

| Path | What it is |
| --- | --- |
| `src/extmodel.py` | Builds stock and extended models; output rows `tied` (repo), `hewitt` or `first` |
| `src/segmentation_mass.py` | Bits per byte on canonical, original and two-path scoring; where probability goes |
| `src/train_newrows.py` | Stage 1, new rows only, the repo recipe scaled to CPU; tied or untied |
| `src/belebele_letter.py` | Belebele scored by answer letter (A to D) |
| `src/align.py` | Byte offsets and shared token boundaries between two segmentations |
| `src/hidden_probe.py` | E13: hidden states and next-token distributions, extended vs stock, at the same text |
| `src/distill_inputrows.py` | E14: new input rows trained by KL to stock at shared boundaries |
| `src/length_bias.py` | Length bias in the team's committed Belebele predictions |
| `src/make_summary.py` | Regenerates `results/SUMMARY.md` from the JSON files |
| `src/make_figures.py` | Paper-style figures in `figures/` from the result files |
| `paper/` | LaTeX draft in the ACL format (`main.tex`, `main.pdf`); `paper/make.sh` rebuilds tables, figures and PDF; `paper/scripts/verify_numbers.py` recomputes every statistic from the raw records, and `paper/AUDIT.md` records the pre-submission number and citation check |
| `results/E*.json` | One file per experiment (see the index below) |
| `results/SUMMARY.md` | Every number in one place, generated |
| `logs/` | Training logs |
| `scripts/` | The exact run order used |
| `round2_pilot/` | The first pilot (December 30), kept for provenance; superseded by E07 and E08 |

## Experiment index

| ID | Question | Setup | File |
| --- | --- | --- | --- |
| E01 | Length bias | Team's 900-question Belebele files, 9 Armenian arms | `E01_length_bias_hye.json` |
| E05 | Untied training | 200 steps x 4 x 256 tokens (205K), lr 1e-3, new input and output rows | `logs/E05_train_untied.log`, `E05_train_untied_config.json` |
| E06 | Untied after training | 40 Belebele passages | `E06_mass_hye_untied_trained205k.json` |
| E07 | Tied after training | Same budget, repo's tied rows | `E07_mass_hye_tied_trained205k_v2.json` |
| E08 | Tied at initialization | Armenian | `E08_mass_hye_tied_init_v2.json` |
| E09 | Tied at initialization | Telugu, Tamil, Amharic | `E09_mass_<lang>_tied_init.json` |
| E10 | Untied (Hewitt) at initialization | All four languages | `E10_mass_<lang>_untied_init.json` |
| E11 | First-piece output rows at initialization | All four languages | `E11_mass_<lang>_firstpiece_init.json` |
| E12 | Answer-letter Belebele | Armenian, first 200 questions: stock, tied trained, untied trained | `E12_letter_hye_*.json` |
| E13 | Hidden-state probe | Armenian, 40 passages + 100 letter prompts: initialization, tied trained, untied trained | `E13_probe_hye_*.json` |
| E14 | Distilled input rows | 200 steps x 4 chunks of ~800 characters, lr 1e-3, KL to stock; Hewitt output rows frozen | `E14_train_distilled_config.json`, `E14_letter_hye_distilled.json`, `E14_probe_hye_distilled.json` |
| E15 | 120-passage reruns with bootstrap intervals | Distilled, tied init, tied trained, untied trained | `E15_mass_hye_*_120p.json` |
| E16 | Distilled input rows, then output rows | E14 rows frozen; new output rows trained 200 steps x 4 x 256 (205K tokens) by LM loss | `E16_*` |
| E17 | Answer-letter Belebele, all 900 questions, letter-prior correction | Stock, tied, untied, distilled | `E17_letter900_hye_*.json` |
| E18 | Data replicate (stream from document 20,000) | Tied training and distillation, letter Belebele and probe | `E18_*` |
| R2 | First pilot (Dec 30) | Superseded by E07 and E08; kept for provenance | `round2_pilot/` |

## Reproduce

```bash
pip install torch transformers datasets tokenizers
R=/path/to/multilingual-tokenizer   # this repository
python src/train_newrows.py --repo $R --output-rows hewitt --steps 200 --out rows_untied.pt
python src/segmentation_mass.py --repo $R --lang hye_Armn --output-rows hewitt --rows rows_untied.pt --out results/E06.json
python src/make_summary.py
```

Trained rows (`*.pt`, about 16 MB each) are not committed; each result file records the rows it
scored and the training configs are in `results/`.

## Related work this builds on

- Hewitt (2021), [Initializing new word embeddings for pretrained language models](https://cs.columbia.edu/~johnhew/vocab-expansion.html): average-of-output-rows start (E10).
- Linder (2025), KTH master's thesis, [arXiv 2508.15807](https://arxiv.org/abs/2508.15807): first-piece head rows (E11) and KL self-distillation of new input rows at aligned positions for code tokens in a 7B model; E14 applies that input step to 4,096 Armenian tokens in a tied 0.6B model.
- Dobler et al. (2025), AweDist, [arXiv 2505.20133](https://arxiv.org/abs/2505.20133): new input rows distilled from hidden states of the original pieces.
- Kaplan et al. (ICLR 2025), [From Tokens to Words](https://arxiv.org/abs/2410.05864), and Mehta et al. (2026), [Defragmenting Language Models](https://arxiv.org/abs/2604.16656): models assemble multi-token words in early layers ("detokenization"), which motivates the layer-wise probe (E13).
- Smith et al. (2026), [arXiv 2607.15232](https://arxiv.org/abs/2607.15232), and Joshi et al. (2026), [arXiv 2608.03494](https://arxiv.org/abs/2608.03494): in-place tokenizer expansion and output-row initialization.

## Limits

One seed, 40 passages per language (120 for the E15 reruns), CPU training at about a tenth of the paper's 2M-token
Stage 1 budget. Results are a pilot for the full-budget GPU runs, not a replacement for them.
