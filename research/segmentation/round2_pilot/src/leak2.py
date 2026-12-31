"""Where does next-token probability go in the extended model, and does Belebele move?

argv: repo out.json rows.pt|mean n_passages n_questions
"""
import json, math, sys, time
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from common_ext import BASE, EOT, build  # noqa: E402

repo, out, rows = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
NP, NQ = int(sys.argv[4]), int(sys.argv[5])
torch.set_num_threads(4)
base_tok, ext_tok, ext, new_ids, new_bytes = build(repo)
first_new, last_new = new_ids[0], new_ids[-1]
if rows == "hewitt":
    # untie: new tokens keep mean-of-pieces INPUT rows, but get a separate OUTPUT row
    # equal to the mean of all original output rows (Hewitt's bound)
    Wout = ext.get_input_embeddings().weight.detach().clone()
    Wout[first_new:last_new + 1] = Wout[:first_new].mean(0)
    ext.lm_head.weight = torch.nn.Parameter(Wout)
    assert ext.lm_head.weight.data_ptr() != ext.get_input_embeddings().weight.data_ptr()
elif rows != "mean":
    with torch.no_grad():
        ext.get_input_embeddings().weight[first_new:last_new + 1] = torch.load(rows)
ext.eval()
stock = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()

# byte string of every extended-vocab token, indexed by its first 1-3 bytes
from tokpremium.vocab import continue_bpe as cb  # noqa: E402  (path set by build)
vocab = ext_tok.backend_tokenizer.get_vocab()
tok_bytes = {}
for piece, i in vocab.items():
    try:
        tok_bytes[i] = cb.piece_bytes(piece)
    except Exception:
        pass
index = defaultdict(list)
for i, b in tok_bytes.items():
    if b:
        index[b[:3]].append(i)
is_new = torch.zeros(last_new + 1, dtype=torch.bool); is_new[first_new:] = True


def consistent_ids(rem: bytes):
    out = []
    for k in (rem[:1], rem[:2], rem[:3]):
        for i in index.get(k, ()):
            b = tok_bytes[i]
            if (len(b) <= 3 and b == k) or (len(b) > 3 and rem.startswith(b)):
                out.append(i)
    return sorted(set(out))


def logprobs(model, ids):
    x = torch.tensor([[EOT] + ids])
    with torch.no_grad():
        return torch.log_softmax(model(x).logits[0, :-1].float(), -1)


bele = load_dataset("facebook/belebele", "hye_Armn", split="test")
passages = list(dict.fromkeys(bele["flores_passage"]))[:NP]
acc = defaultdict(float)
n_pos = 0
LN2 = math.log(2)
t0 = time.time()
for p in passages:
    p = p[:600]
    pb = p.encode()
    ie = ext_tok(p, add_special_tokens=False)["input_ids"]
    io = base_tok(p, add_special_tokens=False)["input_ids"]
    lp = logprobs(ext, ie)
    lpo = logprobs(ext, io)
    acc["bytes"] += len(pb)
    acc["nll_canon"] += -lp.gather(1, torch.tensor(ie)[:, None]).sum().item()
    acc["nll_orig"] += -lpo.gather(1, torch.tensor(io)[:, None]).sum().item()
    acc["nll_stock"] += -logprobs(stock, io).gather(1, torch.tensor(io)[:, None]).sum().item()
    off = 0
    for j, t in enumerate(ie):
        pr = lp[j].exp()
        cons = torch.tensor(consistent_ids(pb[off:]))
        cmask = torch.zeros_like(pr, dtype=torch.bool); cmask[cons] = True
        nm = is_new[: pr.shape[0]]
        acc["p_target"] += pr[t].item()
        acc["mass_new"] += pr[nm].sum().item()
        acc["mass_new_consistent_other"] += pr[nm & cmask].sum().item() - (pr[t].item() if t >= first_new else 0)
        acc["mass_old_consistent_other"] += pr[~nm & cmask].sum().item() - (pr[t].item() if t < first_new else 0)
        acc["mass_new_inconsistent"] += pr[nm & ~cmask].sum().item()
        acc["mass_old_inconsistent"] += pr[~nm & ~cmask].sum().item()
        acc["target_is_new"] += float(t >= first_new)
        n_pos += 1
        off += len(tok_bytes[t])
    assert off == len(pb), (off, len(pb))
print("passages done", round(time.time() - t0), flush=True)

res = {"rows": rows, "passages": len(passages), "positions": n_pos,
       "bpb_canonical": acc["nll_canon"] / LN2 / acc["bytes"],
       "bpb_original_path_ext_model": acc["nll_orig"] / LN2 / acc["bytes"],
       "bpb_stock": acc["nll_stock"] / LN2 / acc["bytes"]}
for k in ["p_target", "mass_new", "mass_new_consistent_other", "mass_old_consistent_other",
          "mass_new_inconsistent", "mass_old_inconsistent", "target_is_new"]:
    res["mean_" + k] = acc[k] / n_pos


# Belebele subset: same scorer as the repo (answer tokens only, sum and per byte)
def prompt_of(r):
    return f"Passage: {r['flores_passage']}\nQuestion: {r['question']}\nAnswer:"


def score(model, tok, prompt, ans, ans_tok=None):
    pi = tok(prompt, add_special_tokens=False)["input_ids"]
    ai = (ans_tok or tok)(" " + ans, add_special_tokens=False)["input_ids"]
    x = torch.tensor([[EOT] + pi + ai])
    with torch.no_grad():
        h = model.model(x).last_hidden_state[0, len(pi):-1]
        lp = torch.log_softmax(model.lm_head(h).float(), -1)
    s = lp.gather(1, torch.tensor(ai)[:, None]).sum().item()
    return s, s / len(ans.encode())


out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)
rows_q = list(bele.select(range(NQ)))
arms = {"ext_canonical": (ext, ext_tok, None),
        "ext_answer_original_path": (ext, ext_tok, base_tok)}
bel = {}
for name, (m, tk, atk) in arms.items():
    right_sum = right_byte = 0
    for r in rows_q:
        sc = [score(m, tk, prompt_of(r), r[f"mc_answer{k}"], atk) for k in range(1, 5)]
        gold = int(r["correct_answer_num"]) - 1
        right_sum += max(range(4), key=lambda k: sc[k][0]) == gold
        right_byte += max(range(4), key=lambda k: sc[k][1]) == gold
    bel[name] = {"sum_logprob": right_sum / NQ, "per_byte": right_byte / NQ}
    print(name, bel[name], round(time.time() - t0), flush=True)
res["belebele_subset"] = {"questions": NQ, **bel}
print(json.dumps(res, indent=1))
out.write_text(json.dumps(res, indent=1))
