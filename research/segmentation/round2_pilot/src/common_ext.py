"""Build the stock and mean-initialized extended Qwen3-0.6B exactly as the repo does."""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

EOT = 151643
BASE = "Qwen/Qwen3-0.6B"


def build(repo: Path, lang: str = "hye_Armn"):
    sys.path.insert(0, str(repo / "src"))
    from tokpremium.vocab import continue_bpe as cb
    from tokpremium.vocab.decompose import decomposer

    base_tok = AutoTokenizer.from_pretrained(BASE)
    spec = cb.load_base_spec(BASE)
    merges = cb.load_merges(repo / f"results/vocab/{lang}/shipped/merges.json")
    ext_spec, new_ids = cb.extend(cb.PRETOKENIZERS["shipped"](spec, lang), merges)
    ext_tok = PreTrainedTokenizerFast(tokenizer_object=cb._tokenizer(ext_spec))
    ext = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    ext.resize_token_embeddings(new_ids[-1] + 1, mean_resizing=False)
    W = ext.get_input_embeddings().weight
    dec = decomposer(spec)
    inv = {v: k for k, v in ext_spec["model"]["vocab"].items()}
    with torch.no_grad():
        for i in new_ids:
            W[i] = W[torch.tensor(dec(inv[i]))].mean(0)
    assert ext.lm_head.weight.data_ptr() == W.data_ptr()
    new_bytes = {i: cb.piece_bytes(inv[i]) for i in new_ids}
    return base_tok, ext_tok, ext, new_ids, new_bytes
