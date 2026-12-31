"""E14. Distilled input rows: teach the new input rows to make the extended model read text the way stock does.

Student: extended Qwen3-0.6B with untied Hewitt output rows (E10 showed this output side is exactly
stock-equivalent), canonical extended segmentation. Teacher: stock Qwen3-0.6B, original segmentation.
Only the new INPUT rows are trained; the transformer, all original rows and the output rows are frozen.

Loss: at every byte offset where both segmentations start a token (so both models have read the same
text), KL(teacher || student) over the original vocabulary. This is the input-row step of Linder's
KL self-distillation (2025, KTH thesis, arXiv 2508.15807), which did the same for code tokens in a
7B code model; there the output rows were then trained with cross-entropy. AweDist (Dobler et al.,
2025, arXiv 2505.20133) is the hidden-state-matching relative. What is new here is the setting:
4,096 tokens in one low-resource script, a 0.6B model with tied embeddings, and an output side held
exactly at stock (Hewitt rows), so any change in E12 letter accuracy is attributable to input rows.

Data: FineWeb-2 (same stream and Belebele-overlap filter as train_newrows.py), cut into ~800-character
chunks at whitespace, each tokenized independently by both tokenizers.
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import shared_boundaries, token_bytes_table  # noqa: E402
from extmodel import BASE, EOT, build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--lang", default="hye_Armn")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--chars", type=int, default=800)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
torch.manual_seed(a.seed)
torch.set_num_threads(4)

base_tok, ext_tok, model, new_ids, cb = build(a.repo, a.lang, "hewitt")
first_new = new_ids[0]
stock = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
for p in stock.parameters():
    p.requires_grad_(False)
tb_e, tb_s = token_bytes_table(ext_tok, cb), token_bytes_table(base_tok, cb)

held = set()
for p in load_dataset("facebook/belebele", a.lang, split="test")["flores_passage"]:
    held.update(s.strip() for s in p.split("\n") if len(s.strip()) > 40)


def chunks(text, n):
    out, cur = [], ""
    for w in text.split(" "):
        cur = f"{cur} {w}" if cur else w
        if len(cur) >= n:
            out.append(cur); cur = ""
    if len(cur) >= n // 2:
        out.append(cur)
    return out


texts, dropped = [], 0
for doc in load_dataset("HuggingFaceFW/fineweb-2", a.lang, split="train", streaming=True):
    if any(h in doc["text"] for h in held):
        dropped += 1
        continue
    texts += chunks(doc["text"], a.chars)
    if len(texts) >= a.steps * a.batch:
        break
texts = texts[: a.steps * a.batch]
print("chunks", len(texts), "documents dropped for Belebele overlap", dropped, flush=True)


def batch(ids_list):
    T = max(len(x) for x in ids_list) + 1
    x = torch.full((len(ids_list), T), EOT); m = torch.zeros_like(x)
    for r, ids in enumerate(ids_list):
        x[r, : len(ids) + 1] = torch.tensor([EOT] + ids); m[r, : len(ids) + 1] = 1
    return x, m


for p in model.parameters():
    p.requires_grad_(False)
W = model.get_input_embeddings().weight
W.requires_grad_(True)
W.register_hook(lambda g: torch.cat([torch.zeros_like(g[:first_new]), g[first_new:]]))
opt = torch.optim.AdamW([W], lr=a.lr, weight_decay=0.0)
warm = min(20, a.steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (a.steps - s) / (a.steps - warm)))
model.train()
t0, losses, n_ext, n_orig, n_pairs = time.time(), [], 0, 0, 0
for s in range(a.steps):
    group = texts[s * a.batch:(s + 1) * a.batch]
    ie = [ext_tok(t, add_special_tokens=False)["input_ids"] for t in group]
    io = [base_tok(t, add_special_tokens=False)["input_ids"] for t in group]
    pairs = [[(i, j) for i, j in shared_boundaries(e, tb_e, o, tb_s) if i > 0] for e, o in zip(ie, io)]
    xe, me = batch(ie); xo, mo = batch(io)
    re = torch.tensor([r for r, P in enumerate(pairs) for _ in P])
    pe = torch.tensor([i for P in pairs for i, _ in P]); po = torch.tensor([j for P in pairs for _, j in P])
    with torch.no_grad():
        t_logp = torch.log_softmax(stock.lm_head(stock.model(xo, attention_mask=mo).last_hidden_state[re, po])
                                   [:, :first_new], -1)
    s_logp = torch.log_softmax(model.lm_head(model.model(xe, attention_mask=me).last_hidden_state[re, pe])
                               [:, :first_new], -1)
    loss = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
    loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    losses.append(loss.item()); n_ext += sum(map(len, ie)); n_orig += sum(map(len, io)); n_pairs += len(pe)
    if s % 10 == 0:
        print(s, round(loss.item(), 4), round(time.time() - t0), flush=True)

torch.save({"input": W.detach()[first_new:].clone(), "output": model.lm_head.weight.detach()[first_new:].clone()},
           a.out)
json.dump({**{k: str(v) for k, v in vars(a).items()}, "extended_tokens": n_ext, "original_tokens": n_orig,
           "aligned_positions": n_pairs, "seconds": round(time.time() - t0),
           "kl_first10": sum(losses[:10]) / 10, "kl_last10": sum(losses[-10:]) / 10, "losses": losses},
          open(a.out.with_suffix(".json"), "w"), indent=1)
print("saved", a.out)
