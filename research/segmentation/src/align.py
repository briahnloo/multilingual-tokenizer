"""Shared helpers: byte offsets of a tokenization and the text positions where two tokenizations agree.

A "boundary" is a byte offset where one token ends and the next begins. At a boundary shared by the
extended (canonical) and stock segmentations, both models have read exactly the same text, so their
hidden states and next-token distributions can be compared directly.
"""
from __future__ import annotations


def token_bytes_table(tok, cb) -> dict[int, bytes]:
    out = {}
    for piece, i in tok.backend_tokenizer.get_vocab().items():
        try:
            out[i] = cb.piece_bytes(piece)
        except Exception:
            pass
    return out


def starts(ids: list[int], tb: dict[int, bytes]) -> list[int]:
    """Byte offset at which each token starts."""
    out, off = [], 0
    for t in ids:
        out.append(off)
        off += len(tb[t])
    return out


def shared_boundaries(ids_a, tb_a, ids_b, tb_b):
    """Pairs (index_a, index_b): token index_a in A and index_b in B start at the same byte.

    With a context-start token prepended, the logits/hidden state at sequence position k
    (0 = the start token) predict token k, so these indices are also the positions to compare.
    """
    sa, sb = starts(ids_a, tb_a), starts(ids_b, tb_b)
    pos_b = {s: j for j, s in enumerate(sb)}
    return [(i, pos_b[s]) for i, s in enumerate(sa) if s in pos_b]
