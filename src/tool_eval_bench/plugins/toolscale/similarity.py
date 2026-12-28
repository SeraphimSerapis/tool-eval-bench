"""Lexical similarity between tool definitions.

The similarity tiers are defined by the catalog's structure. This module is
the independent check: a TF-IDF cosine over the words a model reads in a tool
definition (name, description, and parameter names). It needs no model and no
dependency, so the measured axis is identical on every machine.

Lexical overlap undercounts paraphrase. That is acceptable here because the
measurement confirms the tiers rather than defines them.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9]+")

# Function words carry no signal about what a tool does, and leaving them in
# makes every pair of descriptions look a little alike.
_STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it its of on or that the this to "
    "with without which when where who will can one all any only per than then".split()
)


def text_tokens(text: str) -> list[str]:
    """Content words of free text, tokenized the same way as tool definitions."""
    return [word for word in _WORD_RE.findall(text.lower()) if word not in _STOPWORDS]


def tool_tokens(tool: Mapping[str, Any]) -> list[str]:
    """The words a model reads in an OpenAI-format tool definition."""
    function = tool.get("function", tool)
    parts = [str(function.get("name", "")).replace("_", " "), str(function.get("description", ""))]
    properties = (function.get("parameters") or {}).get("properties") or {}
    parts.extend(str(name).replace("_", " ") for name in properties)
    return text_tokens(" ".join(parts))


class TfidfSpace:
    """TF-IDF vectors with inverse document frequency fitted on a fixed corpus.

    Smoothed IDF, ``ln((1 + n) / (1 + df)) + 1``, gives a word the corpus has
    never seen the highest weight instead of a division by zero, so tools from
    outside the corpus (Category L's set, for one) can be measured in the same
    space.
    """

    def __init__(self, documents: Iterable[Sequence[str]]) -> None:
        df: Counter[str] = Counter()
        n = 0
        for doc in documents:
            n += 1
            df.update(set(doc))
        self._n = n
        self._df = df

    def idf(self, word: str) -> float:
        """Smoothed inverse document frequency of *word*."""
        return math.log((1 + self._n) / (1 + self._df.get(word, 0))) + 1

    def vector(self, tokens: Sequence[str]) -> dict[str, float]:
        """Unit-length TF-IDF vector for *tokens*."""
        counts = Counter(tokens)
        weights = {word: count * self.idf(word) for word, count in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return {}
        return {word: w / norm for word, w in weights.items()}

    @staticmethod
    def cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        """Cosine of two unit vectors."""
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        total = 0.0
        for word, weight in a.items():
            other = b.get(word)
            if other is not None:
                total += weight * other
        return total


class ToolSimilarity:
    """Pairwise similarity between tools, cached by name."""

    def __init__(self, corpus: Iterable[Mapping[str, Any]]) -> None:
        corpus = list(corpus)
        self.space = TfidfSpace(tool_tokens(tool) for tool in corpus)
        self._vectors: dict[str, dict[str, float]] = {}
        self._pair_cache: dict[tuple[str, str], float] = {}
        self._name_to_id: dict[str, int] | None = None
        self._neighbors: list[list[tuple[float, int]]] | None = None
        for tool in corpus:
            self.vector_of(tool)

    def vector_of(self, tool: Mapping[str, Any]) -> dict[str, float]:
        """The cached vector for *tool*, keyed by its function name."""
        name = str(tool.get("function", tool).get("name", ""))
        vector = self._vectors.get(name)
        if vector is None:
            vector = self.space.vector(tool_tokens(tool))
            self._vectors[name] = vector
            self._name_to_id = None
            self._neighbors = None
        return vector

    def _ensure_neighbor_index(
        self,
    ) -> tuple[dict[str, int], list[list[tuple[float, int]]]]:
        """Lazily build a sparse inverted index and descending neighbor lists."""
        if self._name_to_id is not None and self._neighbors is not None:
            return self._name_to_id, self._neighbors
        names = list(self._vectors.keys())
        name_to_id = {name: idx for idx, name in enumerate(names)}
        postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, name in enumerate(names):
            for token, weight in self._vectors[name].items():
                postings[token].append((idx, weight))
        pair_dots: dict[tuple[int, int], float] = defaultdict(float)
        for posting in postings.values():
            plen = len(posting)
            if plen < 2:
                continue
            for a_pos in range(plen):
                idx_a, w_a = posting[a_pos]
                for b_pos in range(a_pos + 1, plen):
                    idx_b, w_b = posting[b_pos]
                    pair_dots[(idx_a, idx_b)] += w_a * w_b
        neighbors: list[list[tuple[float, int]]] = [[] for _ in range(len(names))]
        for (idx_a, idx_b), score in pair_dots.items():
            if score > 0.0:
                neighbors[idx_a].append((score, idx_b))
                neighbors[idx_b].append((score, idx_a))
        for nbr_list in neighbors:
            nbr_list.sort(reverse=True)
        self._name_to_id = name_to_id
        self._neighbors = neighbors
        return name_to_id, neighbors

    def between_names(self, name_a: str, name_b: str) -> float:
        """Cosine similarity of two cached catalog tools by name."""
        key = (name_a, name_b) if name_a <= name_b else (name_b, name_a)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        score = self.space.cosine(self._vectors[name_a], self._vectors[name_b])
        self._pair_cache[key] = score
        return score

    def between(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
        """Cosine similarity of two tool definitions, cached symmetrically by name."""
        name_a = str(a.get("function", a).get("name", ""))
        name_b = str(b.get("function", b).get("name", ""))
        key = (name_a, name_b) if name_a <= name_b else (name_b, name_a)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        score = self.space.cosine(self.vector_of(a), self.vector_of(b))
        self._pair_cache[key] = score
        return score

    def nearest_similarities(self, names: Sequence[str]) -> list[float]:
        """For each distinct catalog tool in *names*, its closest similarity to another."""
        vectors = self._vectors
        # Validate all names upfront so unknown names raise KeyError even when len(names) < 2.
        for name in names:
            _ = vectors[name]
        n = len(names)
        if n < 2:
            return [0.0] * n
        name_to_id, neighbors = self._ensure_neighbor_index()
        qids = [name_to_id[name] for name in names]
        member = set(qids)
        has_duplicates = len(member) < n
        counts: dict[int, int] = {}
        if has_duplicates:
            for qid in qids:
                counts[qid] = counts.get(qid, 0) + 1
        best = [0.0] * n
        for i, qid in enumerate(qids):
            if has_duplicates and counts[qid] > 1 and vectors[names[i]]:
                best[i] = 1.0
                continue
            for score, nbr_id in neighbors[qid]:
                if nbr_id in member:
                    best[i] = score
                    break
        return best
