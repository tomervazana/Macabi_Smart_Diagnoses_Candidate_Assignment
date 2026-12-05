"""Optional dense channel: cross-lingual biomedical embeddings, no translation.

Disabled by default (`C2D_DENSE=0`). It is here because it is the third credible answer
to the cross-lingual problem and belongs in the ablation, not because this dataset needs
it: SapBERT-XLM-R buys paraphrase robustness that largely overlaps with what the
case-based channel already supplies here, while pulling PyTorch and ~2GB into a runtime
image that is otherwise torch-free.

Enabling it:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers
    C2D_DENSE=1 python -m c2d.retrieve.dense     # precompute the code embeddings
    C2D_DENSE=1 uvicorn c2d.api:app

The model (cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR) places Hebrew mentions
and English concept names in one space, which is xMEN's cross-lingual candidate
generation strategy.
"""
from __future__ import annotations

import numpy as np

from c2d import config
from c2d.nlp.segment import Block
from c2d.retrieve.base import Candidate

EMBEDDINGS = config.ARTIFACTS / "dense_code_embeddings.npy"
BATCH = 128


def _load_model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.DENSE_MODEL)
    model = AutoModel.from_pretrained(config.DENSE_MODEL)
    model.eval()
    return tok, model, torch


def encode(texts: list[str]) -> np.ndarray:
    """CLS embeddings, L2-normalised, as SapBERT is used for entity linking."""
    tok, model, torch = _load_model()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            enc = tok(
                texts[i : i + BATCH],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=48,
            )
            cls = model(**enc).last_hidden_state[:, 0, :]
            out.append(cls.cpu().numpy())
    mat = np.vstack(out).astype(np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)


def precompute(index=None) -> None:
    """Embed every code's English description once, at build time."""
    from c2d.retrieve.terminology import TerminologyChannel

    index = index or TerminologyChannel.load().index
    print(f"embedding {len(index.descriptions)} code descriptions ...")
    np.save(EMBEDDINGS, encode(index.descriptions))
    print(f"wrote {EMBEDDINGS}")


class DenseChannel:
    """Cross-lingual dense retrieval over the code descriptions."""

    name = "dense"

    def __init__(self, index, embeddings: np.ndarray):
        self.index = index
        self.embeddings = embeddings

    @classmethod
    def load(cls, index=None) -> "DenseChannel | None":
        """Return None unless the channel is both enabled and prepared."""
        if not config.DENSE_ENABLED or not EMBEDDINGS.exists():
            return None
        from c2d.retrieve.terminology import TerminologyChannel

        index = index or TerminologyChannel.load().index
        return cls(index, np.load(EMBEDDINGS))

    def candidates(self, block: Block, top_k: int = 25) -> list[Candidate]:
        q = encode([block.query])[0]
        sims = self.embeddings @ q
        top = np.argpartition(-sims, min(top_k, sims.size - 1))[:top_k]
        top = top[np.argsort(-sims[top])]
        return [
            Candidate(
                code=self.index.codes[i],
                # cosine in [-1,1] -> [0,1] so it fuses on the same scale as the others
                score=float((sims[i] + 1.0) / 2.0),
                channel=self.name,
                matched_on=self.index.descriptions[i],
                meta={"cosine": round(float(sims[i]), 4)},
            )
            for i in top
        ]


if __name__ == "__main__":
    precompute()
