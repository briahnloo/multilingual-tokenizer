"""Where does the extended model's next-token probability go?

On Belebele passages (first 600 characters each, the repo's bpb convention), score:
  - bits per byte on the canonical extended segmentation (what the paper reports),
  - bits per byte on the original (stock) segmentation, which is also a valid path,
  - a two-path lower bound on the true string probability: log(p_canonical + p_original),
  - stock Qwen3-0.6B on the original segmentation.
At every canonical position, split next-token probability into: the correct token; other
tokens whose bytes match the upcoming text (other valid segmentations); and tokens that do
not match the text, each split by new vs original token. Also records which new tokens absorb
the most mass, and how absorption relates to merge order and token length.
"""
import argparse, json, math, sys, time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extmodel import BASE, EOT, build, load_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--lang", default="hye_Armn")
ap.add_argument("--output-rows", default="tied", choices=["tied", "hewitt", "first"])
ap.add_argument("--rows", default=None, help="trained new rows (.pt); omit for initialization")
ap.add_argument("--passages", type=int, default=40)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
torch.set_num_threads(4)

base_tok, ext_tok, ext, new_ids, cb = build(a.repo, a.lang, a.output_rows)
first_new, last_new = new_ids[0], new_ids[-1]
if a.rows:
    load_rows(ext, a.rows, first_new)
ext.eval()
stock = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()

tok_bytes = {}
for piece, i in ext_tok.backend_tokenizer.get_vocab().items():
    try:
        tok_bytes[i] = cb.piece_bytes(piece)
    except Exception:
        pass
index = defaultdict(list)
for i, b in tok_bytes.items():
    if b:
        index[b[:3]].append(i)


def consistent(rem: bytes) -> list[int]:
    hits = set()
    for k in (rem[:1], rem[:2], rem[:3]):
        for i in index.get(k, ()):
            b = tok_bytes[i]
            if (len(b) <= 3 and b == k) or (len(b) > 3 and rem.startswith(b)):
                hits.add(i)
    return sorted(hits)


def logprobs(model, ids):
    x = torch.tensor([[EOT] + ids])
    with torch.no_grad():
        return torch.log_softmax(model(x).logits[0, :-1].float(), -1)


passages = list(dict.fromkeys(load_dataset("facebook/belebele", a.lang, split="test")["flores_passage"]))[: a.passages]
V = last_new + 1
is_new = torch.zeros(V, dtype=torch.bool); is_new[first_new:] = True
acc = defaultdict(float)
absorbed = torch.zeros(len(new_ids))
n_pos, t0 = 0, time.time()
per_passage = []  # natural-log NLL per passage, for bootstrap intervals in make_summary.py
for p in passages:
    p = p[:600]; pb = p.encode()
    ie = ext_tok(p, add_special_tokens=False)["input_ids"]
    io = base_tok(p, add_special_tokens=False)["input_ids"]
    lp = logprobs(ext, ie)
    lc = lp.gather(1, torch.tensor(ie)[:, None]).sum().item()
    lo = logprobs(ext, io).gather(1, torch.tensor(io)[:, None]).sum().item()
    ls = logprobs(stock, io).gather(1, torch.tensor(io)[:, None]).sum().item()
    acc["bytes"] += len(pb)
    acc["nll_canonical"] -= lc
    acc["nll_original"] -= lo
    acc["nll_two_path"] -= max(lc, lo) + math.log1p(math.exp(-abs(lc - lo)))
    acc["nll_stock"] -= ls
    acc["original_path_wins"] += lo > lc
    per_passage.append({"bytes": len(pb), "nll_canonical": -lc, "nll_original": -lo,
                        "nll_two_path": -(max(lc, lo) + math.log1p(math.exp(-abs(lc - lo)))), "nll_stock": -ls})
    off = 0
    for j, t in enumerate(ie):
        pr = lp[j].exp()
        cm = torch.zeros(V, dtype=torch.bool); cm[consistent(pb[off:])] = True
        tgt = pr[t].item()
        acc["p_correct"] += tgt
        acc["new_valid_other"] += pr[is_new & cm].sum().item() - (tgt if t >= first_new else 0)
        acc["orig_valid_other"] += pr[~is_new & cm].sum().item() - (tgt if t < first_new else 0)
        acc["new_invalid"] += pr[is_new & ~cm].sum().item()
        acc["orig_invalid"] += pr[~is_new & ~cm].sum().item()
        absorbed += (pr * (~cm)).narrow(0, first_new, len(new_ids))
        n_pos += 1
        off += len(tok_bytes[t])
    assert off == len(pb)

LN2 = math.log(2)
bpb = lambda k: acc[k] / LN2 / acc["bytes"]


def spearman(x, y):
    rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx @ ry / (rx.norm() * ry.norm())).item()


share = absorbed / absorbed.sum()
lengths = torch.tensor([len(tok_bytes[i]) for i in new_ids]).float()
order = torch.arange(len(new_ids)).float()  # merge order: earlier = more frequent pair
top = share.argsort(descending=True)[:20]
res = {
    "lang": a.lang, "output_rows": a.output_rows, "rows": a.rows or "initialization",
    "passages": len(passages), "bytes": int(acc["bytes"]), "positions": n_pos, "seconds": round(time.time() - t0),
    "bpb": {"canonical": bpb("nll_canonical"), "original_path": bpb("nll_original"),
            "two_path_bound": bpb("nll_two_path"), "stock": bpb("nll_stock")},
    "original_path_more_likely_share": acc["original_path_wins"] / len(passages),
    "mass_per_position": {k: acc[k] / n_pos for k in
                          ["p_correct", "new_valid_other", "orig_valid_other", "new_invalid", "orig_invalid"]},
    "canonical_tokens_that_are_new": None,
    "invalid_new_mass": {
        "top20_tokens_share": share[top].sum().item(),
        "spearman_vs_merge_order": spearman(share, order),
        "spearman_vs_byte_length": spearman(share, lengths),
        "top20": [{"token": tok_bytes[new_ids[k]].decode("utf-8", "replace"), "merge_rank": int(k),
                   "share": round(share[k].item(), 4)} for k in top.tolist()],
    },
}
cnt = sum(1 for p in passages for t in ext_tok(p[:600], add_special_tokens=False)["input_ids"] if t >= first_new)
res["canonical_tokens_that_are_new"] = cnt / n_pos
res["per_passage"] = per_passage
a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in res.items() if k not in ("invalid_new_mass", "per_passage")}, indent=1))
