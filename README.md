# GPT from Scratch

This repository contains four assignments exploring the implementation of language models from scratch using Python and PyTorch. The project follows the development of language models from basic tokenization to a small GPT architecture.

## Assignments

### Assignment 1 – Byte Pair Encoding (BPE)
Implementation of a BPE tokenizer from scratch, trained on the Tiny Shakespeare dataset.

- Text normalization and subword tokenization.
- Encoding and decoding.
- Vocabulary size and normalization experiments.
- Evaluation using compression ratio, tokens per word, and UNK rate.

### Assignment 2 – N-gram Language Models
Implementation of count-based unigram, bigram, and trigram language models using BPE tokens.

- Laplace (add-one) smoothing.
- Perplexity evaluation.
- Model selection using validation data.
- Text generation with sampling and argmax.

### Assignment 3 – Neural N-gram Language Model
Replacing count-based n-gram models with a neural network built using PyTorch.

- Token embeddings and feedforward layers.
- Model training with AdamW.
- Hyperparameter experiments.
- Perplexity evaluation and text generation.

### Assignment 4 – A Small GPT
Implementation of a GPT-style language model with self-attention.

- Causal self-attention and multi-head attention.
- Positional and token embeddings.
- Transformer blocks with residual connections.
- Training and hyperparameter evaluation.
- Comparison of count-based, neural n-gram, and GPT models.

## Datasets

- [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
- [Penn Treebank – Wall Street Journal](https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt)

## Requirements

- Python 3
- NumPy
- Pandas
- Matplotlib
- PyTorch

## Usage

Each assignment has its own Jupyter notebook. Run the notebooks from top to bottom to reproduce the implementations and experiments.

## Repository Structure

```text
Building-GPT-from-scratch/
│
├── Assignment1/
├── Assignment2/
├── Assignment3/
├── Assignment4/
│
└── README.md
```

*The directory structure may vary depending on the final repository organization.*

