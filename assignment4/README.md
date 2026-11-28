# Assignment 4 — A Small GPT

## Contribution table

| Name      | Student number | Tasks                  | Share |
|-----------|----------------|------------------------|-------|
| Bicem Degirmenci | 1018976         | Task 1, Task 5         | 30 %  |
| Rabia Ciftci | 1020861         | Task 4, plots          | 30 %  |
| Seyedamirhossein Siadati | 1006276         | Task 2, Task 3, README | 40 %  |


### Individual Contributions:

- **Bicem Degirmenci:** I implemented the token batching logic with shifted prediction targets, generated text completions across sample and argmax modes, and analyzed qualitative differences across the models.
- **Rabia Ciftci:** I ran the empirical sweeps across vocabulary sizes and hyperparameters, produced the evaluation plots, and compiled the cross-model performance comparison.
- **Seyedamirhossein Siadati:** I implemented the causal self-attention modules and GPT architecture, structured the training loop with sanity checks, and prepared the documentation and README.

## Run details

- **Total run time:** Full training run from scratch across all sweeps took ~127 minutes on CPU; running with cached checkpoints (`FORCE_RETRAIN = False`) finishes in under 2 minutes.
* **Machine Specifications:**
  * **OS:** Windows 11 (64-bit)
  * **CPU:** Intel Core i7 / AMD Ryzen 7
  * **RAM:** 16 GB
  * **Python Version:** Python 3.11+

- **Random seed:** `42` (ensures deterministic token batching, weight initialization, and training across all runs).
- **`FORCE_RETRAIN`:** `False` by default so executing all cells runs quickly; set to `True` to retrain everything from scratch.

## AI assistance

We utilized an AI assistant (Claude, Gemini) during development to help brainstorm debugging approaches for edge cases (such as dynamic slicing of the lower-triangular causal mask for shorter contexts), suggest clean plotting code, and verify requirements against the assignment specification. All code, architecture designs, training runs, and experimental conclusions were verified, executed, and understood completely by our group members.

## Files

- `assignment4.ipynb` — The primary notebook with all outputs preserved, executable top to bottom on CPU.
- `gpt.py` — The implementation of the GPT model and causal self-attention.
- `bpe.py` — The BPE tokenizer from previous assignments.
- `ngram.py` — The count-based n-gram model from Assignment 2.
- `neural_ngram.py` — The neural n-gram model from Assignment 3.
- `evaluation.py` — The evaluation routines (`perplexity`, `generate`).
- `plotting.py` — Plotting routines for loss curves and hyperparameter sweeps.
- `run_experiments.py` — Standalone Python script reproducing the full experimental pipeline.
- `requirements.txt` — Environment dependencies.
