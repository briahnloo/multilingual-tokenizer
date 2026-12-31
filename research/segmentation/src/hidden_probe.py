"""E13. Where, layer by layer, does an extended model stop representing text the way stock does?

Two probes, both comparing the extended model on its canonical segmentation with stock Qwen3-0.6B
on the original segmentation, at positions where both have read exactly the same bytes:
  1. Belebele passages (first 600 characters): every shared token boundary. Per layer, the mean
     cosine similarity of hidden states, split by whether the extended model's last input token
     was a new token. At the last layer, KL(stock || extended) over the original vocabulary
     (extended renormalized to it) and top-1 agreement.
  2. Answer-letter prompts (the E12 format): the final "Answer:" position, per layer. This is the
     state that chooses A to D, so it links the probe to the letter-accuracy drop.
Hidden states depend only on input rows, so tied and untied models at initialization are the same arm.
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import shared_boundaries, token_bytes_table  # noqa: E402
from extmodel import BASE, EOT, build, load_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--lang", default="hye_Armn")
ap.add_argument("--output-rows", default="tied", choices=["tied", "hewitt"])
ap.add_argument("--rows", default=None)
ap.add_argument("--passages", type=int, default=40)
ap.add_argument("--questions", type=int, default=100)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
torch.set_num_threads(4)

base_tok, ext_tok, ext, new_ids, cb = build(a.repo, a.lang, a.output_rows)
first_new = new_ids[0]
if a.rows:
    load_rows(ext, a.rows, first_new)
ext.eval()
stock = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
tb_e, tb_s = token_bytes_table(ext_tok, cb), token_bytes_table(base_tok, cb)


def hidden(model, ids):
    with torch.no_grad():
        out = model.model(torch.tensor([[EOT] + ids]), output_hidden_states=True)
    return torch.stack(out.hidden_states)[:, 0]  # (layers+1, T, d), index 0 = embeddings


L = ext.config.num_hidden_layers + 1
sums = {k: torch.zeros(L) for k in ("after_new", "after_orig")}
counts = {"after_new": 0, "after_orig": 0}
kl_sum = {"after_new": 0.0, "after_orig": 0.0}
top1 = {"after_new": 0, "after_orig": 0}
t0 = time.time()
ds = load_dataset("facebook/belebele", a.lang, split="test")
passages = list(dict.fromkeys(ds["flores_passage"]))[: a.passages]
for p in passages:
    p = p[:600]
    ie = ext_tok(p, add_special_tokens=False)["input_ids"]
    io = base_tok(p, add_special_tokens=False)["input_ids"]
    he, hs = hidden(ext, ie), hidden(stock, io)
    pairs = [(i, j) for i, j in shared_boundaries(ie, tb_e, io, tb_s) if i > 0]  # skip the start token
    ke = torch.tensor([i for i, _ in pairs]); ks = torch.tensor([j for _, j in pairs])
    cos = torch.nn.functional.cosine_similarity(he[:, ke], hs[:, ks], dim=-1)  # (L, n)
    with torch.no_grad():
        le = torch.log_softmax(ext.lm_head(he[-1, ke])[:, :first_new].float(), -1)
        ls = torch.log_softmax(stock.lm_head(hs[-1, ks])[:, :first_new].float(), -1)
    kl = (ls.exp() * (ls - le)).sum(-1)
    agree = le.argmax(-1) == ls.argmax(-1)
    for n, (i, _) in enumerate(pairs):
        k = "after_new" if ie[i - 1] >= first_new else "after_orig"
        sums[k] += cos[:, n]; counts[k] += 1; kl_sum[k] += kl[n].item(); top1[k] += int(agree[n])

passage_probe = {k: {"positions": counts[k],
                     "cosine_by_layer": [round(x, 4) for x in (sums[k] / max(counts[k], 1)).tolist()],
                     "kl_stock_to_ext_nats": kl_sum[k] / max(counts[k], 1),
                     "top1_agreement": top1[k] / max(counts[k], 1)} for k in sums}


def prompt(r):
    opts = "\n".join(f"{L_}. {r[f'mc_answer{k}']}" for k, L_ in zip(range(1, 5), "ABCD"))
    return f"Passage: {r['flores_passage']}\nQuestion: {r['question']}\n{opts}\nAnswer:"


qsum = torch.zeros(L)
for r in list(ds.select(range(a.questions))):
    t = prompt(r)
    with torch.no_grad():
        he = ext.model(torch.tensor([[EOT] + ext_tok(t, add_special_tokens=False)["input_ids"]]),
                       output_hidden_states=True).hidden_states
        hs = stock.model(torch.tensor([[EOT] + base_tok(t, add_special_tokens=False)["input_ids"]]),
                         output_hidden_states=True).hidden_states
    qsum += torch.tensor([torch.nn.functional.cosine_similarity(x[0, -1], y[0, -1], dim=0).item()
                          for x, y in zip(he, hs)])

res = {"lang": a.lang, "rows": a.rows or "initialization", "passages": len(passages),
       "questions": a.questions, "seconds": round(time.time() - t0),
       "passage_shared_boundaries": passage_probe,
       "letter_prompt_final_position_cosine_by_layer": [round(x, 4) for x in (qsum / a.questions).tolist()]}
a.out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
