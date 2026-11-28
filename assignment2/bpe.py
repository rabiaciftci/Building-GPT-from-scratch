"""
Byte Pair Encoding (BPE) from Scratch
Assignment 2 - GPT from Scratch

This module implements:
1. Text normalization strategies: 'raw', 'lower', 'clean', 'split'
2. BPETokenizer: A fast, deterministic Byte Pair Encoding tokenizer using only Python standard library.
3. WordTokenizer: A frequency-based baseline word tokenizer.
"""

import json
import heapq
import unicodedata
import re
import string
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional, Set, Union


def normalize(text: str, strategy: str = "raw") -> str:
    """
    Normalizes input text according to one of four strategies:
    - 'raw': changes nothing.
    - 'lower': converts all letters to lowercase.
    - 'clean': applies lower, Unicode NFKC, replaces each digit with '0', collapses runs of spaces into one space.
    - 'split': applies clean, then puts a space around each punctuation mark.
    """
    if strategy == "raw":
        return text
    elif strategy == "lower":
        return text.lower()
    elif strategy == "clean":
        text = text.lower()
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[0-9]", "0", text)
        text = re.sub(r" +", " ", text)
        return text
    elif strategy == "split":
        text = normalize(text, strategy="clean")
        punct_pattern = f"([{re.escape(string.punctuation)}])"
        text = re.sub(punct_pattern, r" \1 ", text)
        text = re.sub(r" +", " ", text).strip()
        return text
    else:
        raise ValueError(f"Unknown normalization strategy: '{strategy}'. Supported: 'raw', 'lower', 'clean', 'split'")


class BPETokenizer:
    """
    Byte Pair Encoding Tokenizer built strictly using Python standard library.
    
    Features:
    - Deterministic tie-breaking: ties between pairs with identical highest frequencies
      are resolved by alphabetical order.
    - Optimized merge training with an inverted index and priority queue (heapq).
    - Support for end-of-word markers (e.g. '</w>') and start-of-word markers (e.g. '<w>').
    - Reconstructs word boundaries using boundary markers.
    - Unknown character handling and counting (<unk>).
    """

    def __init__(
        self,
        num_merges: int = 1000,
        end_of_word: Optional[str] = "</w>",
        start_of_word: Optional[str] = None,
        unk_token: str = "<unk>",
        bos_token: str = "<bos>",
        eos_token: str = "<eos>"
    ):
        if end_of_word is not None and start_of_word is not None:
            raise ValueError("end_of_word and start_of_word cannot both be set.")

        self.num_merges = num_merges
        self.end_of_word = end_of_word
        self.start_of_word = start_of_word
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        self.merges: List[Tuple[str, str]] = []
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self.base_vocab: Set[str] = set()
        self.unk_count: int = 0

    def _get_word_symbols(self, word: str) -> Tuple[str, ...]:
        """Splits a single word into initial character symbols with the boundary marker."""
        if not word:
            return ()
        if self.end_of_word:
            # Word of characters: all but last are regular chars; last char has end_of_word attached
            return tuple(list(word[:-1]) + [word[-1] + self.end_of_word])
        elif self.start_of_word:
            # Word of characters: first char has start_of_word attached; remaining are regular chars
            return tuple([self.start_of_word + word[0]] + list(word[1:]))
        else:
            return tuple(list(word))

    def _add_special_tokens(self) -> None:
        """Adds <bos>/<eos> to vocab and id_to_token (after all merges, so existing ids are unchanged)."""
        for tok in (self.bos_token, self.eos_token):
            if tok not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[tok] = new_id
                self.id_to_token[new_id] = tok

    def train(self, train_text: str) -> "BPETokenizer":
        """
        Trains the BPE tokenizer on the training corpus.
        
        1. Counts word types (frequencies).
        2. Splits word types into characters with boundary marker.
        3. Initializes base character vocabulary.
        4. Tracks pair counts and word locations with inverted index.
        5. Iteratively merges the most frequent adjacent pair (alphabetical tie-breaking) for k merges.
        """
        # Step 1: Count word types
        words = train_text.split()
        word_counts = Counter(words)

        # Step 2: Build initial symbols and base vocabulary
        vocab_words: Dict[str, Tuple[str, ...]] = {}
        initial_symbols: Set[str] = set()

        for w in word_counts:
            syms = self._get_word_symbols(w)
            vocab_words[w] = syms
            for s in syms:
                initial_symbols.add(s)

        self.vocab = {self.unk_token: 0}
        if self.end_of_word:
            self.vocab[self.unk_token + self.end_of_word] = 1
        elif self.start_of_word:
            self.vocab[self.start_of_word + self.unk_token] = 1

        self.base_vocab = set(initial_symbols)
        start_idx = len(self.vocab)
        for idx, sym in enumerate(sorted(initial_symbols), start=start_idx):
            self.vocab[sym] = idx
        self.id_to_token = {i: s for s, i in self.vocab.items()}

        if self.num_merges <= 0:
            self.merges = []
            self.merge_ranks = {}
            self._add_special_tokens()
            return self

        # Step 3: Track pair frequencies and inverted index
        pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

        for w, syms in vocab_words.items():
            cnt = word_counts[w]
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pair_counts[p] += cnt
                pair_to_words[p].add(w)

        # Step 4: Max-heap for fast, deterministic extraction
        # Python's heapq is a min-heap. Pushing (-cnt, p) prioritizes:
        # 1. Largest count (smallest -cnt)
        # 2. Alphabetically smallest pair tuple (deterministic tie-breaking)
        heap = [(-cnt, p) for p, cnt in pair_counts.items()]
        heapq.heapify(heap)

        self.merges = []

        # Step 5: Iterative merging
        for _ in range(self.num_merges):
            best_pair = None
            while heap:
                neg_cnt, pair = heapq.heappop(heap)
                current_cnt = pair_counts.get(pair, 0)
                # Verify entry is not stale
                if current_cnt == -neg_cnt and current_cnt > 0:
                    best_pair = pair
                    break

            if best_pair is None:
                # No more pairs to merge
                break

            self.merges.append(best_pair)
            first, second = best_pair
            new_token = first + second

            # Add new token to vocabulary
            if new_token not in self.vocab:
                new_id = len(self.vocab)
                self.vocab[new_token] = new_id
                self.id_to_token[new_id] = new_token

            # Update only affected words
            affected_words = list(pair_to_words[best_pair])
            changed_pairs: Set[Tuple[str, str]] = set()

            for w in affected_words:
                syms = vocab_words[w]
                cnt = word_counts[w]

                # Remove old pairs for word w
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    pair_counts[p] -= cnt
                    changed_pairs.add(p)
                    pair_to_words[p].discard(w)
                    if not pair_to_words[p]:
                        del pair_to_words[p]

                # Merge occurrences of best_pair in word w
                new_syms = []
                i = 0
                n = len(syms)
                while i < n:
                    if i < n - 1 and syms[i] == first and syms[i + 1] == second:
                        new_syms.append(new_token)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                new_syms = tuple(new_syms)
                vocab_words[w] = new_syms

                # Add new pairs for word w
                for i in range(len(new_syms) - 1):
                    p = (new_syms[i], new_syms[i + 1])
                    pair_counts[p] += cnt
                    changed_pairs.add(p)
                    pair_to_words[p].add(w)

            # Push updated pair counts to heap
            for p in changed_pairs:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))

        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._add_special_tokens()
        return self

    def _encode_word(self, word: str) -> List[str]:
        """Encodes a single word into subword tokens using learned merge rules."""
        if not word:
            return []

        # Map characters to initial symbols and handle unknown characters
        raw_syms = list(self._get_word_symbols(word))
        syms = []
        for s in raw_syms:
            if s in self.vocab:
                syms.append(s)
            else:
                self.unk_count += 1
                if self.end_of_word and s.endswith(self.end_of_word):
                    syms.append(self.unk_token + self.end_of_word)
                elif self.start_of_word and s.startswith(self.start_of_word):
                    syms.append(self.start_of_word + self.unk_token)
                else:
                    syms.append(self.unk_token)

        # Iteratively apply earliest learned merge
        while len(syms) >= 2:
            pairs = [(syms[i], syms[i + 1]) for i in range(len(syms) - 1)]
            candidates = [(self.merge_ranks[p], p) for p in pairs if p in self.merge_ranks]
            if not candidates:
                break

            # Choose the merge learned earliest (smallest rank)
            _, best_pair = min(candidates, key=lambda x: x[0])
            first, second = best_pair
            new_syms = []
            i = 0
            n = len(syms)
            while i < n:
                if i < n - 1 and syms[i] == first and syms[i + 1] == second:
                    new_syms.append(first + second)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms

        return syms

    def reset_unk_count(self) -> None:
        """Resets the count of unknown characters encountered."""
        self.unk_count = 0

    def encode(self, text: str) -> List[int]:
        """
        Encodes a string of text into a list of token IDs.
        Maps any character not in training vocabulary to <unk>.
        """
        if not text:
            return []
        words = text.split()
        tokens = []
        for w in words:
            if not w:
                continue
            tokens.extend(self._encode_word(w))
        unk_id = self.vocab.get(self.unk_token, 0)
        return [self.vocab.get(t, unk_id) for t in tokens]

    def decode(self, token_ids: Union[List[int], List[str]]) -> str:
        """
        Decodes a list of token IDs or token strings back into a text string.
        Reconstructs original word boundaries accurately.
        """
        if not token_ids:
            return ""
        if isinstance(token_ids[0], str):
            tokens = token_ids
        else:
            tokens = [self.id_to_token.get(i, self.unk_token) for i in token_ids]

        if self.end_of_word:
            words = []
            curr = []
            for t in tokens:
                if t.endswith(self.end_of_word):
                    curr.append(t[:-len(self.end_of_word)])
                    words.append("".join(curr))
                    curr = []
                else:
                    curr.append(t)
            if curr:
                words.append("".join(curr))
            return " ".join(words)

        elif self.start_of_word:
            words = []
            curr = []
            for t in tokens:
                if t.startswith(self.start_of_word):
                    if curr:
                        words.append("".join(curr))
                    curr = [t[len(self.start_of_word):]]
                else:
                    curr.append(t)
            if curr:
                words.append("".join(curr))
            return " ".join(words)

        else:
            return "".join(tokens)

    def save(self, filepath: str) -> None:
        """Saves tokenizer state (config, vocab, merges, base_vocab) to a JSON file."""
        data = {
            "num_merges": self.num_merges,
            "end_of_word": self.end_of_word,
            "start_of_word": self.start_of_word,
            "unk_token": self.unk_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "merges": self.merges,
            "vocab": self.vocab,
            "base_vocab": sorted(list(self.base_vocab)),
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "BPETokenizer":
        """Loads tokenizer state from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(
            num_merges=data["num_merges"],
            end_of_word=data.get("end_of_word"),
            start_of_word=data.get("start_of_word"),
            unk_token=data.get("unk_token", "<unk>"),
            bos_token=data.get("bos_token", "<bos>"),
            eos_token=data.get("eos_token", "<eos>")
        )
        tok.merges = [tuple(p) for p in data["merges"]]
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok._add_special_tokens()  # no-op if already present (older saved files)
        tok.id_to_token = {i: k for k, i in tok.vocab.items()}
        tok.merge_ranks = {pair: rank for rank, pair in enumerate(tok.merges)}
        if "base_vocab" in data:
            tok.base_vocab = set(data["base_vocab"])
        else:
            merged_tokens = set(a + b for a, b in tok.merges)
            tok.base_vocab = {
                sym for sym in tok.vocab
                if sym not in (tok.unk_token, tok.bos_token, tok.eos_token)
                and not (tok.end_of_word and sym == tok.unk_token + tok.end_of_word)
                and not (tok.start_of_word and sym == tok.start_of_word + tok.unk_token)
                and sym not in merged_tokens
            }
        return tok


class WordTokenizer:
    """
    Baseline frequency-based Word Tokenizer.
    Keeps top `vocab_size` (e.g. 8000) most frequent words and maps all others to <unk>.
    """

    def __init__(self, vocab_size: int = 8000, unk_token: str = "<unk>",
                 bos_token: str = "<bos>", eos_token: str = "<eos>"):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.unk_count: int = 0

    def reset_unk_count(self) -> None:
        """Resets the count of unknown words encountered."""
        self.unk_count = 0

    def train(self, train_text: str) -> "WordTokenizer":
        """Builds vocabulary with top `vocab_size` frequent words."""
        words = train_text.split()
        word_counts = Counter(words)
        # Deterministic sorting: count descending, then alphabetical word
        sorted_words = sorted(word_counts.keys(), key=lambda w: (-word_counts[w], w))
        top_words = sorted_words[:self.vocab_size]

        self.vocab = {self.unk_token: 0}
        for idx, w in enumerate(top_words, start=1):
            self.vocab[w] = idx
        for tok in (self.bos_token, self.eos_token):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
        self.id_to_token = {i: w for w, i in self.vocab.items()}
        return self

    def encode(self, text: str) -> List[int]:
        """Encodes text words into token IDs, mapping OOV words to <unk>."""
        if not text:
            return []
        words = text.split()
        unk_id = self.vocab[self.unk_token]
        token_ids = []
        for w in words:
            if w in self.vocab:
                token_ids.append(self.vocab[w])
            else:
                self.unk_count += 1
                token_ids.append(unk_id)
        return token_ids

    def decode(self, token_ids: Union[List[int], List[str]]) -> str:
        """Decodes token IDs or token strings back to words joined by space."""
        if not token_ids:
            return ""
        if isinstance(token_ids[0], str):
            tokens = token_ids
        else:
            tokens = [self.id_to_token.get(i, self.unk_token) for i in token_ids]
        return " ".join(tokens)

    def save(self, filepath: str) -> None:
        """Saves WordTokenizer vocabulary to JSON."""
        data = {
            "vocab_size": self.vocab_size,
            "unk_token": self.unk_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "vocab": self.vocab,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "WordTokenizer":
        """Loads WordTokenizer from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(vocab_size=data["vocab_size"], unk_token=data.get("unk_token", "<unk>"),
                  bos_token=data.get("bos_token", "<bos>"), eos_token=data.get("eos_token", "<eos>"))
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {i: k for k, i in tok.vocab.items()}
        return tok