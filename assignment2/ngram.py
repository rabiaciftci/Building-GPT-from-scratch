"""
n-gram Language Model with add-one (Laplace) smoothing.
Assignment 2 - GPT from Scratch
"""
import math
from collections import defaultdict

import numpy as np


class NGramLM:
    """
    n-gram language model with add-one (Laplace) smoothing.

    Parameters
    ----------
    n : int
        Order of the model (1, 2, or 3).
    vocab_size : int
        Total vocabulary size V (includes <unk>, <bos>, <eos>).
    """

    def __init__(self, n: int, vocab_size: int):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.V = vocab_size

        # counts[(context_tuple, token)] = count of the n-gram
        self.ngram_counts = defaultdict(int)
        # counts[context_tuple] = count of the (n-1)-gram history
        self.history_counts = defaultdict(int)

    # ---------------------------------------------------------
    def fit(self, sequences):
        """
        Count every n-gram and every (n-1)-gram in the training sequences.
        sequences: list of list of token ids.
        """
        n = self.n
        for seq in sequences:
            L = len(seq)
            for i in range(L):
                token = seq[i]
                # context = previous n-1 tokens (or fewer if at start)
                start = max(0, i - (n - 1))
                context = tuple(seq[start:i])

                self.ngram_counts[(context, token)] += 1
                self.history_counts[context] += 1

    # ---------------------------------------------------------
    def log_prob(self, token, context):
        """
        Return log P(token | context) with add-one smoothing:
            P(w|h) = (c(h,w) + 1) / (c(h) + V)
        Special case: if the context was never seen (c(h) == 0),
        fall back to the uniform unigram probability 1 / V.
        """
        context = tuple(context)
        c_hw = self.ngram_counts.get((context, token), 0)
        c_h = self.history_counts.get(context, 0)

        if c_h == 0:
            # Unseen context → uniform 1/V
            return math.log(1.0 / self.V)

        return math.log((c_hw + 1) / (c_h + self.V))

    # ---------------------------------------------------------
    def next_token_log_probs(self, context):
        """
        Return a numpy array of length V with log P(token | context)
        for every token id in the vocabulary.
        """
        context = tuple(context)
        c_h = self.history_counts.get(context, 0)

        if c_h == 0:
            # Unseen context → uniform 1/V for all tokens
            return np.full(self.V, math.log(1.0 / self.V), dtype=np.float64)

        # Vectorized: count each token in the vocabulary
        log_V_plus_c = math.log(c_h + self.V)
        out = np.empty(self.V, dtype=np.float64)
        for t in range(self.V):
            c_hw = self.ngram_counts.get((context, t), 0)
            out[t] = math.log(c_hw + 1) - log_V_plus_c
        return out