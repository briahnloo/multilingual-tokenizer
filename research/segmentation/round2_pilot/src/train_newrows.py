"""Train only the 4,096 new rows of the extended model (repo recipe, scaled down for CPU).

argv: repo out.pt steps batch lr
"""
import itertools, json, sys, time
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent))
from common_ext import EOT, build  # noqa: E402

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
steps, batch, lr = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
SEQ = 256
torch.manual_seed(0)
torch.set_num_threads(4)

_, ext_tok, model, new_ids, _ = build(repo)
first_new = new_ids[0]
bele = load_dataset("facebook/belebele", "hye_Armn", split="test")
held = set()
for p in bele["flores_passage"]:
    held.update(s.strip() for s in p.split("\n") if s.strip())

stream = load_dataset("HuggingFaceFW/fineweb-2", "hye_Armn", split="train", streaming=True)
buf, seqs, dropped = [], [], 0
need = steps * batch
for doc in stream:
    t = doc["text"]
    if any(h in t for h in held if len(h) > 40):
        dropped += 1
        continue
    buf += [EOT] + ext_tok(t, add_special_tokens=False)["input_ids"]
    while len(buf) >= SEQ:
        seqs.append(buf[:SEQ]); buf = buf[SEQ:]
    if len(seqs) >= need:
        break
print("sequences", len(seqs), "docs dropped for overlap", dropped, flush=True)

for p in model.parameters():
    p.requires_grad_(False)
W = model.get_input_embeddings().weight
W.requires_grad_(True)
W.register_hook(lambda g: torch.cat([torch.zeros_like(g[:first_new]), g[first_new:]]))
opt = torch.optim.AdamW([W], lr=lr, weight_decay=0.0)
warm = min(20, steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
model.train()
t0 = time.time()
for s in range(steps):
    x = torch.tensor(seqs[s * batch:(s + 1) * batch])
    loss = model(x, labels=x).loss
    loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if s % 10 == 0:
        print(s, round(loss.item(), 3), round(time.time() - t0), flush=True)
torch.save(W.detach()[first_new:new_ids[-1] + 1].clone(), out)
json.dump({"steps": steps, "batch": batch, "seq": SEQ, "lr": lr, "tokens": steps * batch * SEQ,
           "seconds": time.time() - t0}, open(str(out) + ".json", "w"))
print("saved", out)
