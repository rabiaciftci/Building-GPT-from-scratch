"""
Evaluation utilities for n-gram and (later) GPT language models.
Assignment 2 - GPT from Scratch
"""
import math
import random

import numpy as np


# ============================================================
# Perplexity
# ============================================================
def perplexity(model, sequences, char_count=None):
    """
    Compute perplexity of a language model on a list of token-id sequences.

    Parameters
    ----------
    model : object with .n and .log_prob(token, context)
        Any language model that exposes a log_prob method.
    sequences : list of list of int
        Each sequence already contains n-1 <bos> at the start and one <eos>
        at the end.
    char_count : int, optional
        Total number of characters in the original text (all sequences
        combined).  If provided, PP_char is also computed and returned.

    Returns
    -------
    pp : float
        Perplexity per predicted token.  N counts every predicted token,
        including <eos>; it does NOT count <bos>.
    pp_char : float or None
        Perplexity per character.  None if char_count is not given.
    """
    total_log = 0.0
    N = 0
    n = model.n

    for seq in sequences:
        for i in range(len(seq)):
            # Skip the leading <bos> tokens: the model never predicts <bos>.
            if i < n - 1:
                continue

            token = seq[i]
            start = max(0, i - (n - 1))
            context = seq[start:i]

            total_log += model.log_prob(token, context)
            N += 1

    if N == 0:
        return float("inf"), float("inf")

    pp = math.exp(-total_log / N)

    if char_count is None or char_count == 0:
        return pp, None

    pp_char = math.exp(-total_log / char_count)
    return pp, pp_char


# ============================================================
# Generation
# ============================================================
def generate(model, tokenizer, prompt, mode="sample",
             max_tokens=50, seed=0, n_special=None):
    """
    Generate text from a language model.

    Works with any model that exposes:
      - .n                 (order of the model; 1 for unigram)
      - .next_token_log_probs(context)  -> numpy array of length V

    No n-gram-specific code here, so the same function will work with the
    GPT from Assignment 3.

    Parameters
    ----------
    model : object with .n and .next_token_log_probs(context)
    tokenizer : object with .encode / .decode and .vocab
        Must contain <bos> and <eos>.
    prompt : str
        Starting text (normalized with 'clean' inside).
    mode : {"argmax", "sample"}
        Decoding strategy.
    max_tokens : int
        Hard cap on the number of generated tokens.
    seed : int
        Random seed (used in sample mode; ignored in argmax).
    n_special : int, optional
        Number of <bos> tokens to prepend.  Defaults to model.n - 1.

    Returns
    -------
    text : str
        Decoded generated text (not including the prompt).
    stopped_by : {"eos", "limit"}
        Why generation stopped.
    """
    # Lazy import so evaluation.py has no hard dependency on bpe.py
    from bpe import normalize

    if n_special is None:
        n_special = model.n - 1

    bos_id = tokenizer.vocab["<bos>"]
    eos_id = tokenizer.vocab["<eos>"]

    # 1) Normalize + encode prompt
    prompt = normalize(prompt, "clean").strip()
    ids = tokenizer.encode(prompt) if prompt else []

    # 2) Prepend n-1 <bos>
    context_full = [bos_id] * n_special + list(ids)

    # 3) Set up RNGs for reproducibility
    rng_np = np.random.default_rng(seed)
    generated = []
    stopped_by = "limit"

    for _ in range(max_tokens):
        # Take the last (n-1) tokens as context
        if model.n > 1:
            ctx = context_full[-(model.n - 1):]
        else:
            ctx = []

        logp = model.next_token_log_probs(ctx)

        if mode == "argmax":
            tok = int(np.argmax(logp))
        elif mode == "sample":
            # Convert log-probs to a stable probability vector
            p = np.exp(logp - np.max(logp))
            p = p / p.sum()
            tok = int(rng_np.choice(len(p), p=p))
        else:
            raise ValueError(f"Unknown mode: {mode!r}. Use 'argmax' or 'sample'.")

        generated.append(tok)
        context_full.append(tok)

        if tok == eos_id:
            stopped_by = "eos"
            break

    # 4) Decode only the generated part, dropping <bos>/<eos>
    generated_clean = [t for t in generated if t not in (bos_id, eos_id)]
    text = tokenizer.decode(generated_clean)

    return text, stopped_by