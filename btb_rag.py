"""btb_rag.py: the small helper every notebook in the Bits to Brains RAG series imports.

One file, no framework. Each episode adds one idea on top of these pieces:
  load_mini_wikipedia()  -> passages, questions (rag-datasets/rag-mini-wikipedia, CC BY 3.0)
  Embedder               -> sentence-transformers wrapper (default BAAI/bge-small-en-v1.5, MIT)
  VectorIndex            -> FAISS inner-product index over normalised vectors
  Generator              -> a free open model, no API key (default Qwen/Qwen3-1.7B, Apache-2.0)
  scoreboard()           -> recall@k and answer accuracy, before vs after, the same table every episode
"""
from __future__ import annotations

import re
import string
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- data

DATASET = "rag-datasets/rag-mini-wikipedia"


def load_mini_wikipedia():
    """Return (passages, questions). questions = [{"q":..., "a":...}, ...]."""
    from datasets import load_dataset

    corpus = load_dataset(DATASET, "text-corpus")
    split = next(iter(corpus.values()))
    col = "passage" if "passage" in split.column_names else split.column_names[0]
    passages = [p.strip() for p in split[col] if p and p.strip()]
    qa = load_dataset(DATASET, "question-answer")
    qsplit = next(iter(qa.values()))
    questions = [{"q": r["question"], "a": str(r["answer"])} for r in qsplit]
    return passages, questions


def scorable(questions, max_words: int = 5):
    """Questions whose answer is a short fact (not yes/no), so 'is the answer in the text?' is a fair test."""
    out = []
    for item in questions:
        a = normalize(item["a"])
        if a in {"yes", "no", ""} or len(a.split()) > max_words:
            continue
        out.append(item)
    return out


# ----------------------------------------------------------------------------- text utils

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
STOPWORDS = set("a an the to of in on at for by from with and or is was were be been it its as that this which who what "
                "when where why how did do does he she they his her their".split())


def _numbers_to_digits(words):
    """'twenty three' -> '23', 'seven' -> '7' (answers and passages write numbers both ways)."""
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in _TENS:
            n = _TENS[w]
            if i + 1 < len(words) and words[i + 1] in _UNITS[1:10]:
                n += _UNITS.index(words[i + 1]); i += 1
            out.append(str(n))
        elif w in _UNITS:
            out.append(str(_UNITS.index(w)))
        else:
            out.append(w)
        i += 1
    return out


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(" " if ch in string.punctuation else ch for ch in text)   # "twenty-three" -> "twenty three"
    words = [w for w in text.split() if w not in {"a", "an", "the"}]
    return " ".join(_numbers_to_digits(words))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def contains_answer(text: str, gold: str, strict: bool = False) -> bool:
    """Does `text` contain the answer `gold`?
    strict=True : the exact answer phrase appears (fails on "Lorenzo Romano Amedeo Carlo Avogadro" vs "Amedeo Avogadro").
    strict=False: every content word of the answer appears somewhere in the text (order-free, numbers as digits).
    Episode 1 shows both, because a metric that is too strict makes a good retriever look bad."""
    t, g = normalize(text), normalize(gold)
    if strict:
        return f" {g} " in f" {t} "
    gold_words = [w for w in g.split() if w not in STOPWORDS] or g.split()
    text_words = set(t.split())
    return bool(gold_words) and all(w in text_words for w in gold_words)


# ----------------------------------------------------------------------------- retrieval

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str | None = None,
                 query_prefix: str = "Represent this sentence for searching relevant passages: "):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix = query_prefix  # BGE v1.5 recommends this prefix for short queries
        self.name = model_name

    def docs(self, texts, batch_size: int = 64) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=True, convert_to_numpy=True).astype("float32")

    def queries(self, texts) -> np.ndarray:
        texts = [self.query_prefix + t for t in texts]
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")


class VectorIndex:
    """Exact search (FAISS IndexFlatIP). Cosine similarity, because the vectors are normalised."""

    def __init__(self, vectors: np.ndarray, texts):
        import faiss

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.texts = list(texts)

    def search(self, query_vecs: np.ndarray, k: int = 5):
        scores, ids = self.index.search(query_vecs, k)
        return [[(self.texts[i], float(s)) for i, s in zip(row_ids, row_s) if i >= 0]
                for row_ids, row_s in zip(ids, scores)]


# ----------------------------------------------------------------------------- generation

class Generator:
    """A free open model run locally. fp16 on a GPU (the Colab T4 has no fast bf16), fp32 on CPU."""

    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B", max_new_tokens: int = 48):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.name = model_name

    def _prompt(self, question: str, context: list[str] | None) -> str:
        if context:
            ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
            user = (f"Answer the question using only the context. Reply with the answer only, in a few words. "
                    f"If the context does not contain it, reply: I don't know.\n\nContext:\n{ctx}\n\nQuestion: {question}")
        else:
            user = f"Answer the question. Reply with the answer only, in a few words.\n\nQuestion: {question}"
        msgs = [{"role": "user", "content": user}]
        try:  # Qwen3: switch the long "thinking" mode off for short factual answers
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def answer(self, questions: list[str], contexts: list[list[str]] | None = None, batch_size: int = 8) -> list[str]:
        outs = []
        for start in range(0, len(questions), batch_size):
            qs = questions[start:start + batch_size]
            cs = contexts[start:start + batch_size] if contexts else [None] * len(qs)
            prompts = [self._prompt(q, c) for q, c in zip(qs, cs)]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            outs += [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
        return outs


# ----------------------------------------------------------------------------- the scoreboard

@dataclass
class Run:
    name: str
    retrieved: list[list[str]] | None = None   # top-k passages per question (None = no retrieval)
    answers: list[str] = field(default_factory=list)
    seconds: float = 0.0


def recall_at_k(retrieved: list[list[str]], golds: list[str], strict: bool = False) -> float:
    """Share of questions where the answer appears in at least one retrieved passage."""
    return float(np.mean([any(contains_answer(p, g, strict) for p in ps) for ps, g in zip(retrieved, golds)]))


def answer_accuracy(answers: list[str], golds: list[str]) -> tuple[float, float]:
    """(exact-ish match: gold contained in the answer, mean token F1)."""
    em = float(np.mean([contains_answer(a, g) for a, g in zip(answers, golds)]))
    f1 = float(np.mean([token_f1(a, g) for a, g in zip(answers, golds)]))
    return em, f1


def scoreboard(runs: list[Run], golds: list[str], k: int = 5):
    """The table that closes every episode. Returns a pandas DataFrame."""
    import pandas as pd

    rows = []
    for r in runs:
        em, f1 = answer_accuracy(r.answers, golds) if r.answers else (float("nan"), float("nan"))
        rows.append({
            "run": r.name,
            f"recall@{k} (exact phrase)": round(recall_at_k(r.retrieved, golds, strict=True), 3) if r.retrieved else None,
            f"recall@{k}": round(recall_at_k(r.retrieved, golds), 3) if r.retrieved else None,
            "answer match": round(em, 3),
            "answer F1": round(f1, 3),
            "seconds": round(r.seconds, 1),
        })
    return pd.DataFrame(rows).set_index("run")


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t
