"""Aho-Corasick multi-pattern string matcher (Trie + BFS failure links).

DSA Connection:
- Naive approach: search K keywords one by one inside a message of length N -> O(K * N).
- Aho-Corasick: build a Trie of all K keywords (total length M) once, wire BFS
  failure links, then scan any message in a SINGLE pass -> O(N + M + Z), where
  Z is the number of matches found.

Even for 10,000+ scam phrases or brand names, scan time stays linear in message length.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class PatternMatch:
    """Represents one matched keyword/phrase inside a scanned string."""

    pattern: str
    category: str
    start: int
    end: int


class _TrieNode:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.fail: _TrieNode | None = None
        # Each output entry is (pattern_text, category)
        self.outputs: list[tuple[str, str]] = []


class AhoCorasick:
    """Multi-pattern substring matcher supporting overlapping & multi-script keywords."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._built = False
        self._pattern_count = 0

    def add_pattern(self, pattern: str, category: str) -> None:
        """Insert a lowercased keyword/phrase into the Trie."""
        text = pattern.lower()
        if not text:
            return
        node = self._root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        node.outputs.append((text, category))
        self._pattern_count += 1
        self._built = False

    def build(self) -> AhoCorasick:
        """Wire BFS failure links and propagate dictionary outputs."""
        queue: deque[_TrieNode] = deque()
        self._root.fail = self._root

        for child in self._root.children.values():
            child.fail = self._root
            queue.append(child)

        while queue:
            current = queue.popleft()
            for ch, nxt in current.children.items():
                fallback = current.fail
                while fallback is not None and fallback is not self._root and ch not in fallback.children:
                    fallback = fallback.fail
                if fallback is not None and ch in fallback.children:
                    nxt.fail = fallback.children[ch]
                else:
                    nxt.fail = self._root
                if nxt.fail.outputs:
                    nxt.outputs.extend(nxt.fail.outputs)
                queue.append(nxt)

        self._built = True
        return self

    def search(self, text: str) -> list[PatternMatch]:
        """Find all matches in `text` in O(len(text) + num_matches) time."""
        if not self._built:
            self.build()
        lower = text.lower()
        matches: list[PatternMatch] = []
        node = self._root

        for idx, ch in enumerate(lower):
            while node is not self._root and ch not in node.children:
                node = node.fail if node.fail is not None else self._root
            if ch in node.children:
                node = node.children[ch]
            if node.outputs:
                for pat, cat in node.outputs:
                    start = idx - len(pat) + 1
                    matches.append(PatternMatch(pattern=pat, category=cat, start=start, end=idx + 1))
        return matches

    def __len__(self) -> int:
        return self._pattern_count


def build_keyword_automaton(category_map: dict[str, list[str]]) -> AhoCorasick:
    """Build an Aho-Corasick matcher from `{category: [keywords...]}`."""
    ac = AhoCorasick()
    for category, words in category_map.items():
        for word in words:
            ac.add_pattern(word, category)
    return ac.build()
