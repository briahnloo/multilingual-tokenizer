"""Stage 1, new rows only (the repo's recipe, scaled down for CPU).

Only the appended rows move; every original row and the transformer stay frozen.
--output-rows tied   : one matrix, as in the repo (the new rows serve as input and output).
--output-rows hewitt : untied; new input rows and new output rows are trained separately.

Data: FineWeb-2 Armenian streamed from the start of the train split, packed into 256-token
sequences with the extended tokenizer, skipping any document containing a Belebele passage line.
"""
import argparse, json, time
from pathlib import Path

import torch
from datasets import load_dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extmodel import EOT, build, load_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--lang", default="hye_Armn")
ap.add_argument("--output-rows", default="tied", choices=["tied", "hewitt"])
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--seq", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip-docs", type=int, default=0, help="start the FineWeb-2 stream after this many documents (data replicate)")
ap.add_argument("--init-rows", default=None, help="start from these new rows (.pt), e.g. distilled input rows")
ap.add_argument("--train", default="both", choices=["both", "output"],
                help="untied only: 'output' freezes the new input rows (E16: distilled input rows, then output rows)")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
torch.manual_seed(a.seed)
torch.set_num_threads(4)

_, ext_tok, model, new_ids, _ = build(a.repo, a.lang, a.output_rows)
first_new = new_ids[0]
if a.init_rows:
    load_rows(model, a.init_rows, first_new)
held = set()
for p in load_dataset("facebook/belebele", a.lang, split="test")["flores_passage"]:
    held.update(s.strip() for s in p.split("\n") if len(s.strip()) > 40)

seqs, buf, dropped = [], [], 0
for doc in load_dataset("HuggingFaceFW/fineweb-2", a.lang, split="train", streaming=True).skip(a.skip_docs):
    if any(h in doc["text"] for h in held):
        dropped += 1
        continue
    buf += [EOT] + ext_tok(doc["text"], add_special_tokens=False)["input_ids"]
    while len(buf) >= a.seq:
        seqs.append(buf[: a.seq]); buf = buf[a.seq:]
    if len(seqs) >= a.steps * a.batch:
        break
print("sequences", len(seqs), "documents dropped for Belebele overlap", dropped, flush=True)

for p in model.parameters():
    p.requires_grad_(False)
params = [] if (a.output_rows == "hewitt" and a.train == "output") else [model.get_input_embeddings().weight]
if a.output_rows == "hewitt":
    params.append(model.lm_head.weight)
for W in params:
    W.requires_grad_(True)
    W.register_hook(lambda g: torch.cat([torch.zeros_like(g[:first_new]), g[first_new:]]))
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
warm = min(20, a.steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (a.steps - s) / (a.steps - warm)))
model.train()
t0, losses = time.time(), []
for s in range(a.steps):
    x = torch.tensor(seqs[s * a.batch:(s + 1) * a.batch])
    loss = model(x, labels=x).loss
    loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    losses.append(loss.item())
    if s % 10 == 0:
        print(s, round(loss.item(), 3), round(time.time() - t0), flush=True)

Win = model.get_input_embeddings().weight.detach()[first_new:].clone()
torch.save(Win if a.output_rows == "tied" else
           {"input": Win, "output": model.lm_head.weight.detach()[first_new:].clone()}, a.out)
json.dump({**{k: str(v) for k, v in vars(a).items()}, "tokens": a.steps * a.batch * a.seq,
           "seconds": round(time.time() - t0), "loss_first10": sum(losses[:10]) / 10,
           "loss_last10": sum(losses[-10:]) / 10, "losses": losses},
          open(a.out.with_suffix(".json"), "w"), indent=1)
print("saved", a.out)
