"""Belebele scored by answer letter, so the score does not depend on how the answer text is tokenized.

All four options are shown; the model's choice is the highest next-token logit among
" A", " B", " C", " D" after "Answer:". These four letters tokenize identically under the
stock and extended vocabularies, unlike the repo's cloze scoring (summed or per-byte
log-probability of the answer text). Only the last position's logits are computed.
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extmodel import BASE, EOT, build, load_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", type=Path, required=True)
ap.add_argument("--lang", default="hye_Armn")
ap.add_argument("--arm", required=True, help="stock | tied | hewitt | first")
ap.add_argument("--rows", default=None)
ap.add_argument("--questions", type=int, default=200)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
torch.set_num_threads(4)

if a.arm == "stock":
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
else:
    _, tok, model, new_ids, _ = build(a.repo, a.lang, a.arm)
    if a.rows:
        load_rows(model, a.rows, new_ids[0])
model.eval()
letters = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in "ABCD"]
assert all(len(x) == 1 for x in letters), letters
letter_ids = [x[0] for x in letters]


def prompt(r):
    opts = "\n".join(f"{L}. {r[f'mc_answer{k}']}" for k, L in zip(range(1, 5), "ABCD"))
    return f"Passage: {r['flores_passage']}\nQuestion: {r['question']}\n{opts}\nAnswer:"


rows = list(load_dataset("facebook/belebele", a.lang, split="test").select(range(a.questions)))
preds, t0 = [], time.time()
for r in rows:
    x = torch.tensor([[EOT] + tok(prompt(r), add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        h = model.model(x).last_hidden_state[0, -1]
        logits = model.lm_head(h).float()
    lp = torch.log_softmax(logits, -1)
    preds.append({"q": r["question_number"], "link": r["link"], "gold": int(r["correct_answer_num"]),
                  "pred": int(torch.stack([logits[i] for i in letter_ids]).argmax()) + 1,
                  "letter_mass": sum(lp[i].exp().item() for i in letter_ids),
                  "letter_logprobs": [round(lp[i].item(), 4) for i in letter_ids]})
acc = sum(p["pred"] == p["gold"] for p in preds) / len(preds)
dist = [sum(p["pred"] == k for p in preds) / len(preds) for k in range(1, 5)]
# Letter-prior correction: subtract each letter's mean log-probability over all questions (a content-free
# prior estimate in the spirit of Zhao et al. 2021 and Zheng et al. 2024) and take the argmax again.
prior = [sum(p["letter_logprobs"][k] for p in preds) / len(preds) for k in range(4)]
acc_debiased = sum(max(range(4), key=lambda k: p["letter_logprobs"][k] - prior[k]) + 1 == p["gold"] for p in preds) / len(preds)
res = {"lang": a.lang, "arm": a.arm, "rows": a.rows, "questions": len(preds), "accuracy": acc, "accuracy_prior_corrected": acc_debiased, "letter_prior_logprobs": prior,
       "prediction_share_A_to_D": dist, "mean_letter_mass": sum(p["letter_mass"] for p in preds) / len(preds),
       "seconds": round(time.time() - t0), "examples": preds}
a.out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
