"""Build the Hebrew-side ICD-10-CM retrieval index.

Each assignable code becomes one short document holding its Hebrew surface forms (the
translated description and inclusion terms) plus the English description, because
Hebrew clinical notes freely embed Latin abbreviations such as EMG, anti-CCP or LDL.

Retrieval is two-stage so that the runtime stays small:
  1. BM25 over word tokens for candidate generation. The BM25 weights depend only on
     term frequency and document length, so the whole weighted matrix is precomputed
     here and a query reduces to summing a few sparse columns.
  2. Character n-gram cosine over the shortlist only, which is what actually copes with
     Hebrew morphology. Fitting the vectoriser here and transforming on demand at query
     time avoids shipping a 75k x vocab matrix.

Run after translate_terms.py:

    python -m c2d.icd.build_index
"""
from __future__ import annotations

import gzip
import json

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from c2d import config
from c2d.icd.index_model import (
    BM25_B,
    BM25_K1,
    MAX_INCLUSION_TERMS,
    TerminologyIndex,
    tokenize,
)
from c2d.icd.tabular import IcdCode, parse_tabular
from c2d.retrieve.base import normalize_hebrew


#: how many Alphabetic Index synonyms to fold into a code's retrieval document
MAX_INDEX_TERMS = 6


def _surface_forms(
    code: IcdCode, he: dict[str, str], index_terms: dict[str, list[str]] | None = None
) -> tuple[str, str]:
    """(retrieval document, hebrew description) for one code.

    A 7th-character code's English description is composed here, not in the XML, so its
    Hebrew form is composed the same way from the translated base and extension phrase.
    """
    he_desc = he.get(code.desc, "")
    if not he_desc and code.base_desc:
        base, phrase = he.get(code.base_desc, ""), he.get(code.extension_phrase, "")
        he_desc = ", ".join(p for p in (base, phrase) if p)
    parts: list[str] = []
    if he_desc:
        parts.append(he_desc)
    for term in code.inclusion_terms[:MAX_INCLUSION_TERMS]:
        if (t := he.get(term, "")):
            parts.append(t)
    # Alphabetic Index synonyms: several English names per code mean several Hebrew
    # renderings, so the note's wording can match whichever convention it uses
    for term in (index_terms or {}).get(code.code, [])[:MAX_INDEX_TERMS]:
        if (t := he.get(term, "")):
            parts.append(t)
        parts.append(term)
    # English forms carry the Latin abbreviations that Hebrew notes reuse verbatim
    parts.append(code.desc)
    parts.extend(code.inclusion_terms[:MAX_INCLUSION_TERMS])
    return normalize_hebrew(" | ".join(parts)), he_desc


def _bm25_matrix(docs: list[str]) -> tuple[sp.csc_matrix, dict[str, int]]:
    vocab: dict[str, int] = {}
    indptr, indices, data = [0], [], []
    for doc in docs:
        counts: dict[int, int] = {}
        for tok in tokenize(doc):
            ti = vocab.setdefault(tok, len(vocab))
            counts[ti] = counts.get(ti, 0) + 1
        indices.extend(counts)
        data.extend(counts.values())
        indptr.append(len(indices))
    tf = sp.csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices), np.asarray(indptr)),
        shape=(len(docs), len(vocab)),
    )
    n_docs = tf.shape[0]
    df = np.diff(tf.tocsc().indptr).astype(np.float32)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    doc_len = np.asarray(tf.sum(axis=1)).ravel()
    avgdl = float(doc_len.mean()) or 1.0

    # BM25 weight per (doc, term); query-independent, so precompute it once
    weighted = tf.tocoo()
    denom_doc = BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len[weighted.row] / avgdl)
    vals = (
        idf[weighted.col]
        * weighted.data
        * (BM25_K1 + 1.0)
        / (weighted.data + denom_doc)
    )
    return (
        sp.csc_matrix(
            (vals.astype(np.float32), (weighted.row, weighted.col)), shape=tf.shape
        ),
        vocab,
    )


def build() -> TerminologyIndex:
    path = config.ARTIFACTS / "icd_terms_he.json.gz"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run `python -m c2d.icd.translate_terms` first "
            "(or restore the committed artifact)"
        )
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        he: dict[str, str] = json.load(fh)
    print(f"loaded {len(he)} Hebrew terminology strings")

    codes = parse_tabular(config.TABULAR_XML)
    n_bill = sum(c.billable for c in codes)
    print(
        f"parsed {len(codes)} codes from the {config.ICD_RELEASE} tabular list "
        f"({n_bill} billable, {len(codes) - n_bill} category-level)"
    )

    index_terms: dict[str, list[str]] = {}
    if config.INDEX_XML.exists():
        from c2d.icd.alphaindex import parse_index

        index_terms = parse_index(config.INDEX_XML)
        n_terms = sum(len(v) for v in index_terms.values())
        print(f"Alphabetic Index: {n_terms} synonyms for {len(index_terms)} codes")

    docs, he_descs = [], []
    for c in codes:
        doc, he_desc = _surface_forms(c, he, index_terms)
        docs.append(doc)
        he_descs.append(he_desc)
    missing = sum(1 for d in he_descs if not d)
    print(f"codes with no Hebrew description: {missing} ({missing/len(codes):.1%})")

    bm25, vocab = _bm25_matrix(docs)
    print(f"BM25 matrix {bm25.shape}, {bm25.nnz} nonzeros, vocab {len(vocab)}")

    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, dtype=np.float32
    )
    char_vec.fit(docs)
    print(f"char n-gram vocabulary: {len(char_vec.vocabulary_)}")

    index = TerminologyIndex(
        codes=[c.code for c in codes],
        docs=docs,
        descriptions=[c.desc for c in codes],
        he_descriptions=he_descs,
        categories=[c.category for c in codes],
        chapters=[c.chapter for c in codes],
        billable=np.fromiter((c.billable for c in codes), dtype=bool, count=len(codes)),
        vocab=vocab,
        bm25=bm25,
        char_vectorizer=char_vec,
    )
    joblib.dump(index, config.TERMINOLOGY_INDEX, compress=3)
    size = config.TERMINOLOGY_INDEX.stat().st_size / 1e6
    print(f"wrote {config.TERMINOLOGY_INDEX} ({size:.1f} MB)")
    return index


if __name__ == "__main__":
    build()
