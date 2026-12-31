"""Build stock and extended Qwen3-0.6B the same way the team repo does, plus an untied variant.

Extended model = stock + appended continued-BPE merges (results/.../merges.json in the repo),
new input rows = mean of each new token's original pieces (repo's mean_init_rows).

Output rows for new tokens:
  tied    (repo default)  the output row IS the input row, so it is also the mean of the pieces.
  hewitt  untied: new output rows = mean of ALL original output rows (Hewitt 2021), which caps
          each new token's share of the softmax partition function.
  first   untied: new output row = output row of the token's FIRST original piece (the head
          heuristic in Linder 2025), so a new token starts with its first piece's logit.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

EOT = 151643  # <|endoftext|>, the repo's context-start token
BASE = "Qwen/Qwen3-0.6B"

# (merges file inside the repo, pre-tokenizer the merges were learned under)
MERGES = {
    "hye_Armn": ("results/vocab/hye_Armn/shipped/merges.json", "shipped"),
    "tel_Telu": ("results/vocab/tel_Telu/keep_marks_target/merges.json", "keep_marks_target"),
    "tam_Taml": ("results/vocab_study/qwen/tam_Taml/keep_marks_target/merges.json", "keep_marks_target"),
    "amh_Ethi": ("results/vocab_study/qwen/amh_Ethi/shipped/merges.json", "shipped"),
}


def repo_modules(repo: Path):
    sys.path.insert(0, str(repo / "src"))
    from tokpremium.vocab import continue_bpe as cb
    from tokpremium.vocab.decompose import decomposer
    return cb, decomposer


def build(repo: Path, lang: str, output_rows: str = "tied"):
    """Return (stock tokenizer, extended tokenizer, extended model, new ids, cb module)."""
    cb, decomposer = repo_modules(repo)
    merges_file, pretok = MERGES[lang]
    base_tok = AutoTokenizer.from_pretrained(BASE)
    spec = cb.load_base_spec(BASE)
    ext_spec, new_ids = cb.extend(cb.PRETOKENIZERS[pretok](spec, lang), cb.load_merges(repo / merges_file))
    ext_tok = PreTrainedTokenizerFast(tokenizer_object=cb._tokenizer(ext_spec))

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model.resize_token_embeddings(new_ids[-1] + 1, mean_resizing=False)
    W = model.get_input_embeddings().weight
    dec = decomposer(spec)
    inv = {v: k for k, v in ext_spec["model"]["vocab"].items()}
    with torch.no_grad():
        for i in new_ids:
            W[i] = W[torch.tensor(dec(inv[i]))].mean(0)
    assert model.lm_head.weight.data_ptr() == W.data_ptr(), "Qwen3-0.6B should tie embeddings"
    if output_rows == "hewitt":
        untie(model, new_ids[0])
    elif output_rows == "first":
        untie(model, new_ids[0])
        with torch.no_grad():
            for i in new_ids:
                model.lm_head.weight[i] = model.get_input_embeddings().weight[dec(inv[i])[0]]
    elif output_rows != "tied":
        raise ValueError(output_rows)
    return base_tok, ext_tok, model, new_ids, cb


def untie(model, first_new: int) -> None:
    """Give the model its own output matrix; new tokens' output rows = mean of original rows."""
    Wout = model.get_input_embeddings().weight.detach().clone()
    with torch.no_grad():
        Wout[first_new:] = Wout[:first_new].mean(0)
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(Wout)
    assert model.lm_head.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr()


def load_rows(model, path: str, first_new: int) -> None:
    """Load trained new rows: a tensor (tied) or a dict with 'input' and 'output' (untied)."""
    rows = torch.load(path)
    with torch.no_grad():
        if isinstance(rows, dict):
            model.get_input_embeddings().weight[first_new:] = rows["input"]
            model.lm_head.weight[first_new:] = rows["output"]
        else:
            model.get_input_embeddings().weight[first_new:] = rows
