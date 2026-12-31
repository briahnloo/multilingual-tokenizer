"""Write the paper's tables (tables/*.tex) from ../results/*.json, so every number is regenerated, not typed."""
import json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R, T = ROOT / "results", Path(__file__).resolve().parents[1] / "tables"
T.mkdir(exist_ok=True)
J = lambda n: json.loads((R / n).read_text())
LN2 = math.log(2)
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
\caption{Before any training (40 Belebele passages per language). Gaps use the two-path bound, the better of the two segmentations. \emph{Wrong}: mean next-token probability on new tokens that do not match the upcoming text. \emph{Target}: share of canonical tokens that are new. Hewitt rows reproduce stock exactly.}
\label{tab:init}
\end{table}
""")

# Table 2: trained arms, Armenian, 120 passages + letter Belebele + probe
stock_letter = J("E12_letter_hye_stock.json")
arms = [("Tied (repo)", "E15_mass_hye_tied_trained205k_120p.json", "E12_letter_hye_tied_trained205k.json", "E13_probe_hye_tied_trained205k.json"),
        ("Untied (Hewitt)", "E15_mass_hye_untied_trained205k_120p.json", "E12_letter_hye_untied_trained205k.json", "E13_probe_hye_untied_trained205k.json"),
        ("Distilled + output", "E16_mass_hye_distilled_then_output_120p.json", "E16_letter_hye_distilled_then_output.json", "E14_probe_hye_distilled.json")]
corr = lambda d: [e["pred"] == e["gold"] for e in d["examples"]]
rows = [r"Stock & -- & -- & 0 & 100 & " + f"{100 * stock_letter['accuracy']:.1f} & -- \\\\", r"\midrule"]
for name, m, l, p in arms:
    pp = J(m)["per_passage"]
    c, t = boot(pp, pp, "nll_canonical", "nll_stock"), boot(pp, pp, "nll_two_path", "nll_stock")
    L, P = J(l), J(p)["passage_shared_boundaries"]["after_new"]
    rows.append(f"{name} & {c[0]:+.3f}\\,\\tiny[{c[1]:.2f}, {c[2]:.2f}] & {t[0]:+.3f}\\,\\tiny[{t[1]:.2f}, {t[2]:.2f}] & "
                f"{P['kl_stock_to_ext_nats']:.2f} & {100 * P['top1_agreement']:.0f} & {100 * L['accuracy']:.1f} & "
                f"{mcnemar(corr(stock_letter), corr(L)):.3f} \\\\")
(T / "trained.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{\bpb\ above stock (120 passages)} & \multicolumn{2}{c}{Reading (after a new token)} & \multicolumn{2}{c}{Belebele, letter} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Arm & Canonical & Two-path & KL (nats) & Top-1 agree (\%) & Acc.\ (\%) & $p$ vs stock \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Armenian after new-row training. Tied and untied arms train on 205K tokens; the distilled arm first distills input rows on 215K tokens, then trains output rows on the same 205K. Brackets: 95\% passage bootstrap. Reading: KL from stock to the extended model over the original vocabulary at shared token boundaries, 40 held-out passages. Belebele: first 200 Armenian questions, answer letter; exact McNemar test.}
\label{tab:trained}
\end{table*}
""")

# Table 3: probe at initialization and after training, both position types
probe = [("Mean-of-pieces start", "E13_probe_hye_init.json"), ("Tied, trained", "E13_probe_hye_tied_trained205k.json"),
         ("Untied, trained", "E13_probe_hye_untied_trained205k.json"), ("Distilled", "E14_probe_hye_distilled.json")]
rows = []
for name, f in probe:
    d = J(f); n, o = d["passage_shared_boundaries"]["after_new"], d["passage_shared_boundaries"]["after_orig"]
    rows.append(f"{name} & {n['kl_stock_to_ext_nats']:.2f} & {o['kl_stock_to_ext_nats']:.2f} & {100 * n['top1_agreement']:.1f} & "
                f"{100 * o['top1_agreement']:.1f} & {d['letter_prompt_final_position_cosine_by_layer'][-1]:.2f} \\\\")
(T / "probe.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{2}{c}{KL (nats)} & \multicolumn{2}{c}{Top-1 (\%)} & Prompt \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Input rows & new & orig. & new & orig. & cos. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Reading probe, Armenian: 5,163 shared boundaries in 40 passages, split by whether the last input token is new (4,296) or original (867). \emph{Prompt cos.}: last-layer cosine with stock at the final position of 100 answer-letter prompts.}
\label{tab:probe}
\end{table}
""")

# Length bias (E01): numbers used in the text
d = J("E01_length_bias_hye.json")
ext = [v["picks_fewest_tokens_sum"] for k, v in d.items() if "stage1" in k]
orig = [v["picks_fewest_tokens_sum"] for k, v in d.items() if "stage1" not in k]
print("fewest-token picks: extended %.1f-%.1f%%, original %.1f-%.1f%%" % (100 * min(ext), 100 * max(ext), 100 * min(orig), 100 * max(orig)))
print("new rows 1e-3 adjusted %.1f vs stock %.1f, p=%.3f" % (100 * d["hye_stage1_new_lr1e-3"]["acc_length_adjusted"],
      100 * d["stock"]["acc_length_adjusted"], d["hye_stage1_new_lr1e-3"]["p_vs_stock_adjusted"]))
print("tables written to", T)
