"""Recompute every statistic quoted in main.tex from the raw per-example and per-passage files.

Independent of make_tables.py and make_summary.py: reads ../results/*.json directly, recomputes
predictions, tests and bootstrap intervals, and prints one line per quoted number.
Run from paper/:  python3 scripts/verify_numbers.py
"""
import json, math, random
from pathlib import Path
from math import comb

R = Path(__file__).resolve().parents[2] / "results"
J = lambda f: json.load(open(R / f))
LN2 = math.log(2)


def binom_two_sided(k, n, p=0.5):
    pk = comb(n, k) * p**k * (1 - p)**(n - k)
    return min(1.0, sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(n + 1)
                        if comb(n, i) * p**i * (1 - p)**(n - i) <= pk * (1 + 1e-9)))


def mcnemar(a, b):  # a, b: lists of 0/1 correctness on the same questions
    b01 = sum(1 for x, y in zip(a, b) if x and not y); b10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b01 + b10
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b01, b10) + 1)) / 2**n)


def letter(f):
    d = J(f); ex = d["examples"]
    lp = [e["letter_logprobs"] for e in ex]
    prior = [sum(x[i] for x in lp) / len(lp) for i in range(4)]
    raw = [int(e["pred"] == e["gold"]) for e in ex]
    # recompute raw prediction from logprobs as a cross-check of the stored pred
    raw2 = [int(max(range(4), key=lambda i: x[i]) + 1 == e["gold"]) for x, e in zip(lp, ex)]
    pc = [int(max(range(4), key=lambda i: x[i] - prior[i]) + 1 == e["gold"]) for x, e in zip(lp, ex)]
    dshare = sum(1 for x in lp if max(range(4), key=lambda i: x[i]) == 3) / len(lp)
    return dict(raw=raw, raw2=raw2, pc=pc, dshare=dshare, gold=[e["gold"] for e in ex],
                stored=d["accuracy"], stored_pc=d.get("accuracy_prior_corrected"))


arms = {"stock": "E17_letter900_hye_stock.json", "tied": "E17_letter900_hye_tied_trained205k.json",
        "untied": "E17_letter900_hye_untied_trained205k.json", "distilled": "E17_letter900_hye_distilled.json",
        "tied_rep": "E18_letter900_hye_tied_rep2.json", "distilled_rep": "E18_letter900_hye_distilled_rep2.json"}
L = {k: letter(v) for k, v in arms.items()}
print("== Answer-letter Belebele (900 questions)")
g = L["stock"]["gold"]; print("gold answer distribution A-D:", [g.count(i) for i in (1, 2, 3, 4)])
for k, v in L.items():
    n = len(v["raw"]); a, c = sum(v["raw"]) / n, sum(v["pc"]) / n
    assert v["raw"] == v["raw2"], k
    print(f"{k:14s} n={n} raw={100*a:.1f} corrected={100*c:.1f} (stored {100*v['stored']:.1f}/{100*v['stored_pc']:.1f})"
          f"  D-share={100*v['dshare']:.1f}  p(corrected vs chance)={binom_two_sided(sum(v['pc']), n, 0.25):.2g}"
          f"  p(raw vs chance)={binom_two_sided(sum(v['raw']), n, 0.25):.2g}")
print("McNemar (raw / corrected):")
for a, b in [("stock", "tied"), ("stock", "untied"), ("stock", "distilled"), ("stock", "tied_rep"),
             ("stock", "distilled_rep"), ("distilled", "tied"), ("distilled", "untied"), ("distilled_rep", "tied_rep"),
             ("tied", "untied")]:
    print(f"  {a} vs {b}: {mcnemar(L[a]['raw'], L[b]['raw']):.3g} / {mcnemar(L[a]['pc'], L[b]['pc']):.3g}")

print("\n== Bits per byte, 120 passages, bootstrap (2,000 resamples, seed 0)")
mass = {"tied": "E15_mass_hye_tied_trained205k_120p.json", "untied": "E15_mass_hye_untied_trained205k_120p.json",
        "dist_out": "E16_mass_hye_distilled_then_output_120p.json"}
P = {k: J(v)["per_passage"] for k, v in mass.items()}
for k in P: assert [p["bytes"] for p in P[k]] == [p["bytes"] for p in P["tied"]]


def gap(pp, idx, col, ref="nll_stock"):
    return sum(pp[i][col] - pp[i][ref] for i in idx) / (LN2 * sum(pp[i]["bytes"] for i in idx))


def ci(fn, n=120, B=2000, seed=0):
    rng = random.Random(seed); v = sorted(fn([rng.randrange(n) for _ in range(n)]) for _ in range(B))
    return v[int(0.025 * B)], v[int(0.975 * B) - 1]


full = list(range(120))
for k, pp in P.items():
    for col in ("nll_canonical", "nll_two_path", "nll_original"):
        lo, hi = ci(lambda idx: gap(pp, idx, col))
        print(f"  {k:9s} {col:14s} {gap(pp, full, col):+.3f} [{lo:.3f}, {hi:.3f}]")
for col in ("nll_canonical", "nll_two_path"):
    f = lambda idx: gap(P["dist_out"], idx, col) - gap(P["untied"], idx, col)
    lo, hi = ci(f); print(f"  paired dist_out - untied {col}: {f(full):+.4f} [{lo:.4f}, {hi:.4f}]")
    f = lambda idx: gap(P["tied"], idx, col) - gap(P["untied"], idx, col)
    lo, hi = ci(f); print(f"  paired tied - untied {col}: {f(full):+.4f} [{lo:.4f}, {hi:.4f}]")
u = J(mass["untied"])["bpb"]; print(f"  untied canonical vs two-path relative gap: {100*(u['canonical']-u['two_path_bound'])/u['canonical']:.1f}%")
t = J(mass["tied"])["bpb"]; print(f"  tied canonical vs two-path relative gap: {100*(t['canonical']-t['two_path_bound'])/t['canonical']:.1f}%")

print("\n== Initialization, 40 passages")
for lang, a, b, c in [("hye", "E08_mass_hye_tied_init_v2.json", "E10_mass_hye_Armn_untied_init.json", "E11_mass_hye_Armn_firstpiece_init.json"),
                      ("amh", "E09_mass_amh_Ethi_tied_init.json", "E10_mass_amh_Ethi_untied_init.json", "E11_mass_amh_Ethi_firstpiece_init.json"),
                      ("tam", "E09_mass_tam_Taml_tied_init.json", "E10_mass_tam_Taml_untied_init.json", "E11_mass_tam_Taml_firstpiece_init.json"),
                      ("tel", "E09_mass_tel_Telu_tied_init.json", "E10_mass_tel_Telu_untied_init.json", "E11_mass_tel_Telu_firstpiece_init.json")]:
    row = []
    for f in (a, b, c):
        d = J(f)["bpb"]; row.append((min(d["canonical"], d["original_path"], d["two_path_bound"]) - d["stock"],
                                     d["canonical"] - d["stock"], d["original_path"] - d["stock"]))
    m = J(a)
    print(f"  {lang} stock={J(a)['bpb']['stock']:.3f} tied best={row[0][0]:+.3f} (canon {row[0][1]:+.3f}, orig {row[0][2]:+.3f})"
          f"  hewitt best={row[1][0]:+.2e} (canon {row[1][1]:+.3f})  first best={row[2][0]:+.3f}"
          f"  wrong-new={100*m['mass_per_position']['new_invalid']:.1f}% target-new={100*m['canonical_tokens_that_are_new']:.1f}%")
m = J("E08_mass_hye_tied_init_v2.json")
print(f"  hye tied init p_correct={100*m['mass_per_position']['p_correct']:.2f}% top20={100*m['invalid_new_mass']['top20_tokens_share']:.1f}%"
      f" spearman(merge order)={m['invalid_new_mass']['spearman_vs_merge_order']:.3f}")
print(f"  Hewitt bound log(1+4096/151669) = {math.log(1+4096/151669):.4f} nats")

print("\n== Reading probe")
for f in ["E13_probe_hye_init.json", "E13_probe_hye_tied_trained205k.json", "E13_probe_hye_untied_trained205k.json",
          "E14_probe_hye_distilled.json", "E18_probe_hye_tied_rep2.json", "E18_probe_hye_distilled_rep2.json"]:
    d = J(f)["passage_shared_boundaries"]
    print(f"  {f:40s} " + "  ".join(f"{k}: n={v['positions']} KL={v['kl_stock_to_ext_nats']:.3f} top1={100*v['top1_agreement']:.1f}"
                                     for k, v in d.items()))

print("\n== Training configs")
for f in ["E05_train_untied_config.json", "E07_train_tied_config.json", "E14_train_distilled_config.json",
          "E16_train_distilled_then_output_config.json", "E18_train_tied_rep2_config.json", "E18_train_distilled_rep2_config.json"]:
    d = J(f); print(f"  {f:45s} minutes={float(d['seconds'])/60:.1f} " +
                    " ".join(f"{k}={d[k]}" for k in ("steps", "batch", "seq", "chars", "lr", "tokens", "extended_tokens", "original_tokens", "skip_docs", "kl_first10", "kl_last10") if k in d))
for f in ["E17_letter900_hye_stock.json"]:
    print(f"  {f}: {J(f)['seconds']/60:.0f} minutes for 900 questions")

print("\n== Cloze predictions of the released study (E01)")
for k, v in J("E01_length_bias_hye.json").items():
    print(f"  {k:28s} acc={100*v['acc_sum']:.1f} fewest-tokens={100*v['picks_fewest_tokens_sum']:.1f} "
          f"adjusted={100*v['acc_length_adjusted']:.1f} p_raw={v['p_vs_stock_raw']:.3f} p_adj={v['p_vs_stock_adjusted']:.3f}")
