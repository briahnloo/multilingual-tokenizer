"""Write the paper's tables (tables/*.tex) from ../results/*.json, so every number is regenerated, not typed."""
import json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R, T = ROOT / "results", Path(__file__).resolve().parents[1] / "tables"
T.mkdir(exist_ok=True)
J = lambda n: json.loads((R / n).read_text())
LN2 = math.log(2)
pfmt = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
pg = lambda p: f"{p:.1g}"  # p-value to one significant figure
sg = lambda x: "0.000" if abs(x) < 5e-4 else f"{x:+.3f}"


def mcnemar(a, b):
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and (not y) for x, y in zip(a, b)); n = n01 + n10
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0


def boot(pa, pb, key, refkey=None, n=2000, seed=0):
    rng = random.Random(seed)
    refkey = refkey or key
    g = lambda I: (sum(pa[i][key] for i in I) - sum(pb[i][refkey] for i in I)) / LN2 / sum(pa[i]["bytes"] for i in I)
    d = sorted(g([rng.randrange(len(pa)) for _ in pa]) for _ in range(n))
    return g(range(len(pa))), d[int(.025 * n)], d[int(.975 * n)]


# Table 1: initialization, four languages
langs = [("hye_Armn", "Armenian"), ("amh_Ethi", "Amharic"), ("tam_Taml", "Tamil"), ("tel_Telu", "Telugu")]
rows = []
for code, name in langs:
    t = J("E08_mass_hye_tied_init_v2.json" if code == "hye_Armn" else f"E09_mass_{code}_tied_init.json")
    u, f = J(f"E10_mass_{code}_untied_init.json"), J(f"E11_mass_{code}_firstpiece_init.json")
    s = t["bpb"]["stock"]
    best = lambda d: d["bpb"]["two_path_bound"] - s
    rows.append(f"{name} & {s:.3f} & {best(t):+.3f} & {sg(u['bpb']['original_path'] - s)} & {best(f):+.3f} & "
                f"{100 * t['mass_per_position']['new_invalid']:.0f} & {100 * t['canonical_tokens_that_are_new']:.0f} \\\\")
(T / "init.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lcccccc}
\toprule
 & & \multicolumn{3}{c}{\bpb\ above stock} & \multicolumn{2}{c}{Tied (\%)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}
Language & Stock & Tied & Hewitt & First & Wrong & Target \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Before any training (40 Belebele passages per language). Gaps use the two-path bound, the better of the two segmentations. \emph{Wrong}: mean next-token probability on new tokens that do not match the upcoming text. \emph{Target}: share of canonical tokens that are new. Hewitt rows match stock to within $3\times10^{-5}$ \bpb\ on the original segmentation, but cost +1.2 to +2.3 on the canonical one, where they give new tokens almost no probability.}
\label{tab:init}
\end{table}
""")

# Table 2: trained arms, Armenian, 120 passages + letter Belebele + probe
stock_letter = J("E17_letter900_hye_stock.json")
arms = [("Tied", "E15_mass_hye_tied_trained205k_120p.json", "E17_letter900_hye_tied_trained205k.json", "E13_probe_hye_tied_trained205k.json"),
        ("Untied (Hewitt)", "E15_mass_hye_untied_trained205k_120p.json", "E17_letter900_hye_untied_trained205k.json", "E13_probe_hye_untied_trained205k.json"),
        ("Distilled + output", "E16_mass_hye_distilled_then_output_120p.json", "E17_letter900_hye_distilled.json", "E14_probe_hye_distilled.json")]
corr = lambda d: [e["pred"] == e["gold"] for e in d["examples"]]
corr_pc = lambda d: [max(range(4), key=lambda j: e["letter_logprobs"][j] - d["letter_prior_logprobs"][j]) + 1 == e["gold"]
                     for e in d["examples"]]
rows = [r"Stock & -- & -- & 0 & 100 & " + f"{100 * stock_letter['accuracy']:.1f} & {100 * stock_letter['accuracy_prior_corrected']:.1f} & -- \\\\", r"\midrule"]
for name, m, l, p in arms:
    pp = J(m)["per_passage"]
    c, t = boot(pp, pp, "nll_canonical", "nll_stock"), boot(pp, pp, "nll_two_path", "nll_stock")
    L, P = J(l), J(p)["passage_shared_boundaries"]["after_new"]
    rows.append(f"{name} & {c[0]:+.3f}\\,\\tiny[{c[1]:.2f}, {c[2]:.2f}] & {t[0]:+.3f}\\,\\tiny[{t[1]:.2f}, {t[2]:.2f}] & "
                f"{P['kl_stock_to_ext_nats']:.2f} & {100 * P['top1_agreement']:.0f} & {100 * L['accuracy']:.1f} & "
                f"{100 * L['accuracy_prior_corrected']:.1f} & {pfmt(mcnemar(corr_pc(stock_letter), corr_pc(L)))} \\\\")
(T / "trained.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{\bpb\ above stock (120 passages)} & \multicolumn{2}{c}{Reading, after a new token} & \multicolumn{3}{c}{Belebele by answer letter (900)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}
Arm & Canonical & Two-path & KL (nats) & Top-1 (\%) & Acc.\ (\%) & Corrected (\%) & $p$ vs stock \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Armenian after new-row training. Tied and untied arms train on 205K tokens; the distilled arm first distills input rows on 215K tokens, then trains output rows on the same 205K. Brackets: 95\% passage bootstrap. Reading: KL from stock to the extended model over the original vocabulary at shared token boundaries, 40 held-out passages. Belebele: all 900 Armenian questions, highest of the four letter logits; \emph{Corrected}: after subtracting each letter's mean log-probability over the 900 questions; exact McNemar test on corrected predictions. Chance is 25\%. The output stage of the distilled arm leaves its input rows and original output rows unchanged, so its reading and Belebele columns are those of the distilled input rows.}
\label{tab:trained}
\end{table*}
""")

# Table 3: probe at initialization and after training, both position types
probe = [("Initialization", "E13_probe_hye_init.json"), ("Tied, trained", "E13_probe_hye_tied_trained205k.json"),
         ("Untied, trained", "E13_probe_hye_untied_trained205k.json"), ("Distilled", "E14_probe_hye_distilled.json"),
         ("Tied, replicate", "E18_probe_hye_tied_rep2.json"), ("Distilled, replicate", "E18_probe_hye_distilled_rep2.json")]
rows = []
for name, f in probe:
    if name == "Tied, replicate":
        rows.append(r"\midrule")
    d = J(f); n, o = d["passage_shared_boundaries"]["after_new"], d["passage_shared_boundaries"]["after_orig"]
    rows.append(f"{name} & {n['kl_stock_to_ext_nats']:.2f} & {o['kl_stock_to_ext_nats']:.2f} & {100 * n['top1_agreement']:.1f} & "
                f"{100 * o['top1_agreement']:.1f} \\\\")
(T / "probe.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{KL (nats)} & \multicolumn{2}{c}{Top-1 (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Input rows & new & orig. & new & orig. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Reading probe, Armenian: 5,163 shared boundaries in 40 passages, split by whether the extended model's last input token is new (4,296) or original (867). Top-1: agreement with the original model. KL is from the original model to the extended model over the original vocabulary.}
\label{tab:probe}
\end{table}
""")

# Numbers used in the running text
def letter(n):
    return J(n) if (R / n).exists() else None
Ls, Lt, Lu, Ld = (letter(f"E17_letter900_hye_{k}.json") for k in ("stock", "tied_trained205k", "untied_trained205k", "distilled"))
Rt, Rd = letter("E18_letter900_hye_tied_rep2.json"), letter("E18_letter900_hye_distilled_rep2.json")
acc = lambda d, k="accuracy": "??" if d is None else f"{100 * d[k]:.1f}"
ptxt = lambda a, b: "{=}??" if a is None or b is None else (lambda p: "{<}0.001" if p < 0.001 else "{=}" + f"{p:.3f}")(mcnemar(corr(a), corr(b)))
gain = "??" if None in (Lt, Lu, Ld) else f"{100 * (Ld['accuracy'] - max(Lt['accuracy'], Lu['accuracy'])):.1f}"
num = {"LetterStock": acc(Ls), "LetterTied": acc(Lt), "LetterUntied": acc(Lu), "LetterDistilled": acc(Ld),
       "LetterStockPC": acc(Ls, "accuracy_prior_corrected"), "LetterTiedPC": acc(Lt, "accuracy_prior_corrected"),
       "LetterUntiedPC": acc(Lu, "accuracy_prior_corrected"), "LetterDistilledPC": acc(Ld, "accuracy_prior_corrected"),
       "DistilledGain": gain, "DistVsTiedP": ptxt(Ld, Lt), "DistVsUntiedP": ptxt(Ld, Lu),
       "DistVsTiedPCP": "{=}??" if None in (Ld, Lt) else "{=}" + f"{mcnemar(corr_pc(Ld), corr_pc(Lt)):.2f}",
       "DistVsUntiedPCP": "{=}??" if None in (Ld, Lu) else "{=}" + f"{mcnemar(corr_pc(Ld), corr_pc(Lu)):.2f}",
       # ranges over all five extended models (three first-slice arms and two replicates)
       "ExtVsStockPCRange": "??" if None in (Ls, Lt, Lu, Ld, Rt, Rd) else "{}--{}".format(
           *(pg(f(mcnemar(corr_pc(Ls), corr_pc(x)) for x in (Lt, Lu, Ld, Rt, Rd))) for f in (min, max))),
       "ExtPCMin": "??" if None in (Lt, Lu, Ld, Rt, Rd) else f"{100 * min(x['accuracy_prior_corrected'] for x in (Lt, Lu, Ld, Rt, Rd)):.1f}",
       "ExtPCMax": "??" if None in (Lt, Lu, Ld, Rt, Rd) else f"{100 * max(x['accuracy_prior_corrected'] for x in (Lt, Lu, Ld, Rt, Rd)):.1f}",
       "GoldMaxShare": "??" if Ls is None else f"{100 * max([e['gold'] for e in Ls['examples']].count(i) for i in (1, 2, 3, 4)) / len(Ls['examples']):.1f}",
       "DShareRange": "??" if None in (Lt, Lu, Ld) else "{:.0f}--{:.0f}".format(
           100 * min(x["prediction_share_A_to_D"][3] for x in (Lt, Lu, Ld)), 100 * max(x["prediction_share_A_to_D"][3] for x in (Lt, Lu, Ld))),
       "DShareStock": "??" if Ls is None else f"{100 * Ls['prediction_share_A_to_D'][3]:.0f}",
       "LetterTiedRepPC": acc(Rt, "accuracy_prior_corrected"), "LetterDistilledRepPC": acc(Rd, "accuracy_prior_corrected"),
       "RepPCP": "{=}??" if None in (Rd, Rt) else "{=}" + f"{mcnemar(corr_pc(Rd), corr_pc(Rt)):.2f}",
       **{f"ProbeRep{k}{m}": ("??" if not (R / f"E18_probe_hye_{f}_rep2.json").exists() else
            (lambda P: f"{P['kl_stock_to_ext_nats']:.2f}" if m == "KL" else f"{100 * P['top1_agreement']:.0f}")(
                J(f"E18_probe_hye_{f}_rep2.json")["passage_shared_boundaries"]["after_new"]))
          for k, f in (("Dist", "distilled"), ("Tied", "tied")) for m in ("KL", "Top")},
       "LetterTiedRep": acc(Rt), "LetterDistilledRep": acc(Rd), "RepP": ptxt(Rd, Rt)}
(T / "numbers.tex").write_text("% Written by scripts/make_tables.py from ../results; do not edit.\n" +
                               "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in num.items()))

# Length bias (E01): numbers used in the text
d = J("E01_length_bias_hye.json")
ext = [v["picks_fewest_tokens_sum"] for k, v in d.items() if "stage1" in k]
orig = [v["picks_fewest_tokens_sum"] for k, v in d.items() if "stage1" not in k]
print("fewest-token picks: extended %.1f-%.1f%%, original %.1f-%.1f%%" % (100 * min(ext), 100 * max(ext), 100 * min(orig), 100 * max(orig)))
print("new rows 1e-3 adjusted %.1f vs stock %.1f, p=%.3f" % (100 * d["hye_stage1_new_lr1e-3"]["acc_length_adjusted"],
      100 * d["stock"]["acc_length_adjusted"], d["hye_stage1_new_lr1e-3"]["p_vs_stock_adjusted"]))
print("tables written to", T)
