"""Belebele length bias per Armenian arm, from the committed per-question scores.
argv: path to results/armenian_matched/belebele"""
import glob, json, math, sys
from pathlib import Path

def load(f):
    return list(json.load(open(f))["models"].values())[0]["examples"]

def mcnemar(a, b):
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and (not y) for x, y in zip(a, b)); n = n01 + n10
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0

arms = {Path(f).stem: load(f) for f in sorted(glob.glob(str(Path(sys.argv[1]) / "*.json")))}
out = {}
for name, ex in arms.items():
    sc = lambda e, k, m: e["scores"][k][m]
    fewest = sum(e["pred_sum_logprob"] - 1 == min(range(4), key=lambda k: sc(e, k, "answer_tokens")) for e in ex) / len(ex)
    longest = sum(e["pred_logprob_per_byte"] - 1 == max(range(4), key=lambda k: sc(e, k, "answer_bytes")) for e in ex) / len(ex)
    num = den = 0.0
    for e in ex:
        s = [o["sum_logprob"] for o in e["scores"]]; b = [o["answer_bytes"] for o in e["scores"]]
        ms, mb = sum(s) / 4, sum(b) / 4
        num += sum((x - ms) * (y - mb) for x, y in zip(s, b)); den += sum((y - mb) ** 2 for y in b)
    slope = num / den
    adj = [max(range(4), key=lambda k: sc(e, k, "sum_logprob") - slope * sc(e, k, "answer_bytes")) == e["gold"] - 1 for e in ex]
    raw = [e["pred_sum_logprob"] == e["gold"] for e in ex]
    out[name] = dict(acc_sum=sum(raw) / len(ex), picks_fewest_tokens_sum=fewest, picks_longest_per_byte=longest,
                     slope_nats_per_byte=slope, acc_length_adjusted=sum(adj) / len(ex), _raw=raw, _adj=adj)
for name, r in out.items():
    r["p_vs_stock_raw"] = mcnemar(out["stock"]["_raw"], r["_raw"]); r["p_vs_stock_adjusted"] = mcnemar(out["stock"]["_adj"], r["_adj"])
print(json.dumps({k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in out.items()}, indent=1))
