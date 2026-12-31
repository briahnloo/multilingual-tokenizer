# Pre-submission audit (December 31, 2026)

## Numbers
`scripts/verify_numbers.py` recomputes every statistic in the paper from the raw per-question
(`letter_logprobs`) and per-passage (`per_passage`) records, independently of `make_tables.py`:
letter predictions with and without the prior correction, exact McNemar and binomial tests,
2,000-resample passage bootstrap intervals, initialization gaps, probe values and run times.
Output: `verify_output.txt`. Every number in the text, tables and figures matches.

Corrections made from the audit:
- Abstract range of bias-corrected accuracy now covers all five extended models, replicates
  included (24.8-26.3%, was 25.6-26.3%); the McNemar range vs. the original model is 0.002-0.04.
- Hewitt rows: "reproduce stock exactly" -> within 3e-5 bpb on the original segmentation, and
  +1.2 to +2.3 bpb on the canonical one (they give new tokens almost no probability). Now stated.
- First-piece rows: "hundreds of new tokens share each first piece" -> measured: 22-121 distinct
  first pieces per language, one of which starts more than 2,000 of the 4,096 new tokens.
- Gold Belebele answers are not balanced (B correct for 27.9%); now stated.
- Length-adjusted cloze result is significant at lr 1e-3 (p=0.044) but not at 1e-4 (p=0.058); now stated.
- "One in three positions" -> 29-33%; "hundreds of positions per passage" -> on the order of a hundred.
- Abstract no longer quotes the 0.02-0.035 bpb cost as distillation's (it belongs to the second stage).
- Limitations: the doubled training text applies to the distilled-then-output arm only.
- Appendix: removed unmeasured forward-pass time and memory figures; replaced with measured run times.

## Citations (each checked against the paper, December 31)
| Key | Checked | Change |
|---|---|---|
| joshi-etal-2026-beyond | arXiv 2608.03494 | Claim narrowed: init loss is not a reliable guide to the best initializer once training starts (they test early continued pretraining, not final loss); Hindi, untied model |
| smith-etal-2026-inplace | arXiv 2607.15232, Table 3 | 5.8-point zero-shot drop, tied LFM2 model, effects not separated: correct |
| mehta-etal-2026-defragmenting | arXiv 2604.16656 | Initializes from hidden states at the layer where the word is assembled; removed as support for "early and middle layers" (that is Kaplan et al.) |
| kaplan-etal-2025-tokens | arXiv 2410.05864, ICLR 2025 | "early and middle layers": quoted in their abstract |
| linder-2025-vocabulary | arXiv 2508.15807 | KL at aligned positions, 7B code model (DeepSeek Coder), first-constituent output rows: correct |
| dobler-etal-2026-token | ICLR 2026 proceedings | Was cited as a 2025 arXiv preprint "AweDist"; now ICLR 2026 with its published title |
| hewitt-2021-initializing | columbia.edu page | Bound is stated for one new word, log(1+1/n); the paper now says we sum it over k tokens |
| minixhofer-etal-2025-universal | NeurIPS 2025, arXiv 2503.20083 | Aligned chunks, binarised likelihoods: correct |
| chirkova-etal-2023-marginalize | ACL 2023 short | "no larger than 0.5% in most cases", GPT-2 and BLOOM: wording aligned |
| gu-etal-2025-olmes | Findings NAACL 2025, 5020-5048 | Correct |
| zheng-etal-2024-large | ICLR 2024 | PriDe estimates prior from permutations; our correction now described as differing |
| purason-etal-2026-teaching | Findings EACL 2026, 6492-6516 | Correct |
| mundra, cao-rimell, holtzman, dobler-de-melo, bandarkar | ACL Anthology | Venues and pages correct |
| penedo-etal-2025-fineweb2 | official README | Matches the authors' own citation |
| qwen3-2025, sun-etal-2024-massive | arXiv / COLM 2024 | Correct |

Team-paper claims (1.133 vs 1.125 bpb, 4.1 points, p=0.010, 2.0M-token budget, lr 1e-3, warmup and
decay, Stage 2 trains the whole model) checked against the team's LaTeX source.

## Submission (NAACL 2027 SRW, https://naacl27-srw.github.io/)
- Due January 11, 2027, 11:59 PM AoE, on OpenReview, with a separate student-status PDF.
- Long papers: 8 content pages; short: 4. This draft's main text is about 4.5 pages, so it is a
  long paper as is, or needs about half a page cut to be a short one.
- `acl.sty` and `acl_natbib.bst` are byte-identical to the current acl-org/acl-style-files master.
- Open items for the authors: (1) this paper and the team paper would both go to the SRW and share
  data, so each must disclose the other on the form; (2) anonymized code (e.g. anonymous.4open.science
  or a scrubbed zip) is not made yet; (3) the AI-assistance sentence in the Ethics statement must
  match what was actually done and the course policy.
