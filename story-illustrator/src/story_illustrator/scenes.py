import re
from typing import List, Dict

import nltk


def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")


def split_story_into_summaries(text: str, max_scenes: int = 6) -> List[Dict]:
    """
    Lightweight scene splitter. Prefer to produce up to 'max_scenes' chunks.
    Strategy:
    - Start with sentence tokenization.
    - If sentences < max_scenes, further split long sentences into clauses.
    - Distribute units into exactly min(max_scenes, len(units)) ordered groups.
    Returns list of dicts: {id, summary}
    """
    _ensure_nltk()
    sentences = nltk.tokenize.sent_tokenize(text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    units = list(sentences)
    # If we have fewer sentences than requested scenes, split sentences into clauses
    if len(units) < max_scenes:
        expanded: List[str] = []
        for s in units:
            clauses = _split_into_clauses(s)
            # Avoid producing extremely small fragments; recombine minimal ones
            cleaned = _recombine_short_clauses(clauses)
            expanded.extend(cleaned)
        units = [u.strip() for u in expanded if u.strip()]

    target = min(max_scenes, max(1, len(units)))
    groups: List[List[str]] = _distribute_in_order(units, target)

    scenes: List[Dict] = []
    for g in groups:
        summary = _summarize_chunk_simple(g)
        scenes.append({"id": len(scenes), "summary": summary})
    return scenes


def _summarize_chunk_simple(sents: List[str]) -> str:
    # Simple summary: keep first sentence, add key entities (proper nouns) from rest
    first = sents[0]
    rest = " ".join(sents[1:])
    ents = _extract_candidates(rest)
    ent_str = ", ".join(sorted(set(ents)))
    if ent_str:
        return f"{first} Key elements: {ent_str}."
    return first


def _extract_candidates(text: str) -> List[str]:
    # Very rough: Title-cased words as character/place candidates
    return re.findall(r"\b([A-Z][a-zA-Z]{2,})\b", text)


def _split_into_clauses(sentence: str) -> List[str]:
    # Split by punctuation and common conjunctions as a heuristic
    # Keep delimiters as breaks but not included
    parts = re.split(r"[,;:\u2013\u2014\-]|\band\b|\bbut\b|\bthen\b", sentence)
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts if parts else [sentence]


def _recombine_short_clauses(clauses: List[str], min_len: int = 40) -> List[str]:
    # Merge tiny fragments to keep coherence
    out: List[str] = []
    buf = ""
    for c in clauses:
        if not buf:
            buf = c
        elif len(buf) < min_len:
            buf = f"{buf}, {c}"
        else:
            out.append(buf)
            buf = c
    if buf:
        out.append(buf)
    return out


def _distribute_in_order(units: List[str], groups: int) -> List[List[str]]:
    # Balanced K-partition preserving order; first 'r' groups get one extra
    n = len(units)
    k = max(1, min(groups, n))
    base = n // k
    r = n % k
    sizes = [base + (1 if i < r else 0) for i in range(k)]
    res: List[List[str]] = []
    idx = 0
    for sz in sizes:
        res.append(units[idx : idx + sz])
        idx += sz
    return res
