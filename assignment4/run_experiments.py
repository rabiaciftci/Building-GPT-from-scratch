import os
import time
import json
import random
import urllib.request
import pathlib
import hashlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from bpe import BPETokenizer, normalize
from evaluation import perplexity, generate
from ngram import NGramLM
from neural_ngram import NeuralNGramLM, train_neural_ngram
from gpt import GPT, Head, MultiHeadAttention, FeedForward, Block, train, get_batch
from plotting import plot_loss_curve, plot_metric_vs_x, plot_hparam_pair

SEED = 42

def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
print(f"Random seed used for this run: {SEED}")

# The CPU column of the hyperparameter table in the handout (Section 3).
CPU_CONFIG = dict(n_embd=128, n_head=4, n_layer=3, block_size=64,
                   batch_size=32, lr=1e-3, dropout=0.1, max_steps=2000)

# If True, retrain everything even if a checkpoint / cached result exists.
# Leave False for a normal re-run: finished experiments are loaded from
# models/ instead of being retrained, which keeps a full re-run well under
# the 40-minute budget mentioned in the handout.
FORCE_RETRAIN = False

# Directories
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

RUN_T0 = time.time()

# 1. Prepare Shakespeare data
raw_path = "data/tinyshakespeare.txt"
if not os.path.exists(raw_path):
    print("Downloading Tiny Shakespeare...")
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    urllib.request.urlretrieve(url, raw_path)

with open(raw_path, encoding="utf-8") as f:
    lines = [normalize(l, "clean").strip() for l in f]
lines = [l for l in lines if l]

n_total = len(lines)
n_train = int(0.80 * n_total)
n_val = int(0.10 * n_total)

train_lines = lines[:n_train]
val_lines = lines[n_train:n_train + n_val]
test_lines = lines[n_train + n_val:]

val_chars = sum(len(l) for l in val_lines)
test_chars = sum(len(l) for l in test_lines)

for name, data in [("train", train_lines), ("val", val_lines), ("test", test_lines)]:
    with open(f"data/{name}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(data))

train_text = open("data/train.txt", encoding="utf-8").read()

# 2. Prepare WSJ data
wsj_url = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt"
wsj_path = "data/ptb.test.txt"
if not os.path.exists(wsj_path):
    print("Downloading WSJ test set...")
    urllib.request.urlretrieve(wsj_url, wsj_path)

p = pathlib.Path(wsj_path)
print("WSJ lines:", len(p.read_text(encoding="utf-8").splitlines()))
print("WSJ MD5:", hashlib.md5(p.read_bytes()).hexdigest())

with open(wsj_path, encoding="utf-8") as f:
    wsj_lines = [l.replace("<unk>", "unknown") for l in f]
wsj_lines = [normalize(l, "clean").strip() for l in wsj_lines]
wsj_lines = [l for l in wsj_lines if l]
wsj_chars = sum(len(l) for l in wsj_lines)

def encode_file(tok, path, n, bos_id, eos_id):
    seqs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = normalize(line, "clean").strip()
            if not line:
                continue
            ids = tok.encode(line)
            if ids:
                seqs.append([bos_id] * (n - 1) + ids + [eos_id])
    return seqs

def encode_lines(tok, lines_list, n, bos_id, eos_id):
    seqs = []
    for line in lines_list:
        ids = tok.encode(line)
        if ids:
            seqs.append([bos_id] * (n - 1) + ids + [eos_id])
    return seqs

def get_bpe_tokenizer(k):
    tok = BPETokenizer(num_merges=k)
    tok.train(train_text)
    for special in ["<bos>", "<eos>"]:
        if special not in tok.vocab:
            tok.vocab[special] = len(tok.vocab)
            tok.id_to_token[len(tok.id_to_token)] = special
    return tok

results_path = "models/experiment_results.json"
results = {}
if os.path.exists(results_path) and not FORCE_RETRAIN:
    try:
        with open(results_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    except Exception:
        results = {}

def save_results():
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

print("Training BPE tokenizer for k=1000...")
tok_1000 = get_bpe_tokenizer(1000)
bos_1000, eos_1000 = tok_1000.vocab["<bos>"], tok_1000.vocab["<eos>"]
V_1000 = len(tok_1000.vocab)

train_ids_1000 = encode_file(tok_1000, "data/train.txt", 3, bos_1000, eos_1000)
val_ids_1000 = encode_file(tok_1000, "data/val.txt", 3, bos_1000, eos_1000)
test_ids_1000 = encode_file(tok_1000, "data/test.txt", 3, bos_1000, eos_1000)
wsj_ids_1000 = encode_lines(tok_1000, wsj_lines, 3, bos_1000, eos_1000)

train_data_1000 = torch.tensor([tok for seq in train_ids_1000 for tok in seq], dtype=torch.long)
val_data_1000 = torch.tensor([tok for seq in val_ids_1000 for tok in seq], dtype=torch.long)
test_data_1000 = torch.tensor([tok for seq in test_ids_1000 for tok in seq], dtype=torch.long)

print(f"V_1000: {V_1000}")
print(f"Train tokens: {len(train_data_1000)}, Val tokens: {len(val_data_1000)}, Test tokens: {len(test_data_1000)}")

# ============================================================
# Task 1: Blocks of tokens
# ============================================================
print("\n=======================================================")
print("Task 1: Blocks of tokens")
print("=======================================================")

block_size = CPU_CONFIG["block_size"]
batch_size = CPU_CONFIG["batch_size"]

set_seed(SEED)
xb_demo, yb_demo = get_batch(train_data_1000, block_size, batch_size, device)
print("x shape:", tuple(xb_demo.shape), " y shape:", tuple(yb_demo.shape))
print("x[0, :12] =", xb_demo[0, :12].tolist())
print("y[0, :12] =", yb_demo[0, :12].tolist())

manual_check_ok = torch.equal(xb_demo[:, 1:], yb_demo[:, :-1])
print(f"Manual check -- y[:, t] == x[:, t+1] for every t: {manual_check_ok}")
for t in range(5):
    print(f"  t={t}: x[0,{t + 1}]={xb_demo[0, t + 1].item()}  ==  y[0,{t}]={yb_demo[0, t].item()}")
assert manual_check_ok, "get_batch is not producing correctly shifted targets"

# ============================================================
# Task 2: Self-attention shape demonstration
# ============================================================
print("\n=======================================================")
print("Task 2: Self-attention shapes")
print("=======================================================")

n_embd = CPU_CONFIG["n_embd"]
n_head = CPU_CONFIG["n_head"]
head_size = n_embd // n_head
assert n_embd % n_head == 0, "n_embd must divide by n_head"
print(f"n_embd={n_embd}, n_head={n_head}, head_size={head_size}")

set_seed(SEED)
tok_emb_table_demo = nn.Embedding(V_1000, n_embd).to(device)
pos_emb_table_demo = nn.Embedding(block_size, n_embd).to(device)

xb_demo, yb_demo = get_batch(train_data_1000, block_size, batch_size, device)
B_demo, T_demo = xb_demo.shape
tok_emb_demo = tok_emb_table_demo(xb_demo)
pos_emb_demo = pos_emb_table_demo(torch.arange(T_demo, device=device))
x_demo = tok_emb_demo + pos_emb_demo  # broadcast add, NOT concatenation
print("token embedding shape:", tuple(tok_emb_demo.shape))
print("position embedding shape:", tuple(pos_emb_demo.shape))
print("x = tok_emb + pos_emb shape:", tuple(x_demo.shape))

head_demo = Head(n_embd, head_size, block_size).to(device)
print("one Head output shape:", tuple(head_demo(x_demo).shape))

mha_demo = MultiHeadAttention(n_embd, n_head, block_size, CPU_CONFIG["dropout"]).to(device)
print("MultiHeadAttention output shape:", tuple(mha_demo(x_demo).shape))

ffwd_demo = FeedForward(n_embd, CPU_CONFIG["dropout"]).to(device)
print("FeedForward output shape:", tuple(ffwd_demo(x_demo).shape))

block_demo = Block(n_embd, n_head, block_size, CPU_CONFIG["dropout"]).to(device)
print("Block output shape:", tuple(block_demo(x_demo).shape), "(matches input shape: residual connections)")

with torch.no_grad():
    short_head = Head(n_embd, head_size, block_size).to(device)
    x_short = x_demo[:, :5, :]
    out_short = short_head(x_short)
    print("Head output on a shorter-than-block_size sequence (T=5):", tuple(out_short.shape))
    print("tril sliced to tril[:5,:5] is lower-triangular:",
          bool(torch.equal(short_head.tril[:5, :5], torch.tril(torch.ones(5, 5)))))

# ============================================================
# Task 3: Baseline Model
# ============================================================
print("\n=======================================================")
print("Task 3: Baseline Model (k=1000 / CPU default)")
print("=======================================================")
set_seed(SEED)
baseline_model = GPT(
    vocab_size=V_1000,
    n_embd=CPU_CONFIG["n_embd"],
    n_head=CPU_CONFIG["n_head"],
    n_layer=CPU_CONFIG["n_layer"],
    block_size=CPU_CONFIG["block_size"],
    dropout=CPU_CONFIG["dropout"]
).to(device)

num_params_baseline = sum(p.numel() for p in baseline_model.parameters())
print(f"Number of parameters: {num_params_baseline}")

# Check 1: initial loss should be near ln(V)
baseline_model.eval()
with torch.no_grad():
    x_check = train_data_1000[:64].unsqueeze(0).to(device)
    y_check = train_data_1000[1:65].unsqueeze(0).to(device)
    _, init_loss = baseline_model(x_check, y_check)
print(f"Initial loss: {init_loss.item():.4f} (Expected near ln(V) = {np.log(V_1000):.4f})")

baseline_ckpt = "models/gpt_baseline_k1000.pt"
if os.path.exists(baseline_ckpt) and "baseline" in results and not FORCE_RETRAIN:
    print("Loading baseline model from checkpoint...")
    baseline_model.load_state_dict(torch.load(baseline_ckpt, map_location=device))
    baseline_train_time = results["baseline"]["train_time"]
    baseline_history = results["baseline"]["history"]
else:
    t0 = time.time()
    baseline_history = train(
        baseline_model,
        train_data_1000,
        val_data=val_data_1000,
        max_steps=CPU_CONFIG["max_steps"],
        lr=CPU_CONFIG["lr"],
        batch_size=CPU_CONFIG["batch_size"],
        eval_interval=200,
        device=device
    )
    baseline_train_time = time.time() - t0
    print(f"Baseline training time: {baseline_train_time:.2f} s")
    torch.save(baseline_model.state_dict(), baseline_ckpt)

    print("Evaluating baseline model...")
    pp_val_1000, pp_char_val_1000 = perplexity(baseline_model, val_ids_1000, char_count=val_chars)
    pp_test_1000, pp_char_test_1000 = perplexity(baseline_model, test_ids_1000, char_count=test_chars)
    pp_wsj_1000, pp_char_wsj_1000 = perplexity(baseline_model, wsj_ids_1000, char_count=wsj_chars)

    results["baseline"] = {
        "num_params": num_params_baseline,
        "init_loss": init_loss.item(),
        "expected_init_loss": float(np.log(V_1000)),
        "train_time": baseline_train_time,
        "history": baseline_history,
        "val_pp_token": pp_val_1000,
        "val_pp_char": pp_char_val_1000,
        "test_pp_token": pp_test_1000,
        "test_pp_char": pp_char_test_1000,
        "wsj_pp_token": pp_wsj_1000,
        "wsj_pp_char": pp_char_wsj_1000
    }
    save_results()

print(f"Baseline Val PP: {results['baseline']['val_pp_token']:.3f}, Val PP_char: {results['baseline']['val_pp_char']:.3f}")
print(f"Baseline Test PP: {results['baseline']['test_pp_token']:.3f}, Test PP_char: {results['baseline']['test_pp_char']:.3f}")
print(f"Baseline WSJ PP: {results['baseline']['wsj_pp_token']:.3f}, WSJ PP_char: {results['baseline']['wsj_pp_char']:.3f}")

plot_loss_curve(
    results["baseline"]["history"],
    "GPT baseline (k=1000): training vs. validation loss",
    save_path="models/baseline_loss.png"
)

# ============================================================
# Task 4 - Experiment 1: Vary k (k=250, 4000; 1000 = baseline)
# ============================================================
print("\n=======================================================")
print("Task 4 - Experiment 1: Vary k in {250, 1000, 4000}")
print("=======================================================")

exp1_results = results.get("exp1", {})

for k_val in [250, 4000]:
    k_key = str(k_val)
    ckpt_path = f"models/gpt_exp1_k{k_val}.pt"
    if k_key in exp1_results and os.path.exists(ckpt_path) and not FORCE_RETRAIN:
        print(f"k={k_val} already completed.")
        continue

    print(f"\n--- Training for k={k_val} ---")
    tok_k = get_bpe_tokenizer(k_val)
    bos_k, eos_k = tok_k.vocab["<bos>"], tok_k.vocab["<eos>"]
    V_k = len(tok_k.vocab)

    train_ids_k = encode_file(tok_k, "data/train.txt", 3, bos_k, eos_k)
    val_ids_k = encode_file(tok_k, "data/val.txt", 3, bos_k, eos_k)
    test_ids_k = encode_file(tok_k, "data/test.txt", 3, bos_k, eos_k)

    train_data_k = torch.tensor([tok for seq in train_ids_k for tok in seq], dtype=torch.long)
    val_data_k = torch.tensor([tok for seq in val_ids_k for tok in seq], dtype=torch.long)

    set_seed(SEED)
    model_k = GPT(
        vocab_size=V_k,
        n_embd=CPU_CONFIG["n_embd"],
        n_head=CPU_CONFIG["n_head"],
        n_layer=CPU_CONFIG["n_layer"],
        block_size=CPU_CONFIG["block_size"],
        dropout=CPU_CONFIG["dropout"]
    ).to(device)

    t0 = time.time()
    hist_k = train(
        model_k,
        train_data_k,
        val_data=val_data_k,
        max_steps=CPU_CONFIG["max_steps"],
        lr=CPU_CONFIG["lr"],
        batch_size=CPU_CONFIG["batch_size"],
        eval_interval=200,
        device=device
    )
    t_train = time.time() - t0
    torch.save(model_k.state_dict(), ckpt_path)

    print(f"Evaluating k={k_val}...")
    pp_val_k, pp_char_val_k = perplexity(model_k, val_ids_k, char_count=val_chars)
    pp_test_k, pp_char_test_k = perplexity(model_k, test_ids_k, char_count=test_chars)

    exp1_results[k_key] = {
        "k": k_val,
        "vocab_size": V_k,
        "num_params": sum(p.numel() for p in model_k.parameters()),
        "train_time": t_train,
        "history": hist_k,
        "val_pp_token": pp_val_k,
        "val_pp_char": pp_char_val_k,
        "test_pp_token": pp_test_k,
        "test_pp_char": pp_char_test_k
    }
    results["exp1"] = exp1_results
    save_results()

    print(f"k={k_val} Val PP: {pp_val_k:.3f}, Val PP_char: {pp_char_val_k:.3f}")
    print(f"k={k_val} Test PP: {pp_test_k:.3f}, Test PP_char: {pp_char_test_k:.3f}")

# Add baseline as k=1000 entry in exp1 if not present
exp1_results["1000"] = {
    "k": 1000,
    "vocab_size": V_1000,
    "num_params": results["baseline"]["num_params"],
    "train_time": results["baseline"]["train_time"],
    "history": results["baseline"]["history"],
    "val_pp_token": results["baseline"]["val_pp_token"],
    "val_pp_char": results["baseline"]["val_pp_char"],
    "test_pp_token": results["baseline"]["test_pp_token"],
    "test_pp_char": results["baseline"]["test_pp_char"]
}
results["exp1"] = exp1_results
save_results()

_ks = [250, 1000, 4000]
plot_metric_vs_x(
    _ks,
    {
        "validation PP/char": [exp1_results[str(k)]["val_pp_char"] for k in _ks],
        "test PP/char": [exp1_results[str(k)]["test_pp_char"] for k in _ks],
    },
    xlabel="number of BPE merges (k)",
    ylabel="perplexity per character",
    title="GPT: perplexity per character vs. k",
    save_path="models/exp1_k_curve.png"
)

# ============================================================
# Task 4 - Experiment 2: Two Hyperparameters
# (n_layer in [1, 2, 3] and lr in [3e-4, 1e-3, 3e-3])
# ============================================================
print("\n=======================================================")
print("Task 4 - Experiment 2: Two Hyperparameters")
print("=======================================================")

exp2_results = results.get("exp2", {"n_layer": {}, "lr": {}})

# Hyperparameter 1: n_layer
for nl in [1, 2]:
    nl_key = str(nl)
    ckpt_path = f"models/gpt_exp2_nlayer{nl}.pt"
    if nl_key in exp2_results.get("n_layer", {}) and os.path.exists(ckpt_path) and not FORCE_RETRAIN:
        print(f"n_layer={nl} already completed.")
        continue

    print(f"\n--- Training n_layer={nl} ---")
    set_seed(SEED)
    model_nl = GPT(
        vocab_size=V_1000,
        n_embd=CPU_CONFIG["n_embd"],
        n_head=CPU_CONFIG["n_head"],
        n_layer=nl,
        block_size=CPU_CONFIG["block_size"],
        dropout=CPU_CONFIG["dropout"]
    ).to(device)

    t0 = time.time()
    hist_nl = train(
        model_nl,
        train_data_1000,
        val_data=val_data_1000,
        max_steps=CPU_CONFIG["max_steps"],
        lr=CPU_CONFIG["lr"],
        batch_size=CPU_CONFIG["batch_size"],
        eval_interval=200,
        device=device
    )
    t_train = time.time() - t0
    torch.save(model_nl.state_dict(), ckpt_path)

    print(f"Evaluating n_layer={nl}...")
    pp_val_nl, pp_char_val_nl = perplexity(model_nl, val_ids_1000, char_count=val_chars)

    exp2_results["n_layer"][nl_key] = {
        "n_layer": nl,
        "num_params": sum(p.numel() for p in model_nl.parameters()),
        "train_time": t_train,
        "val_pp_token": pp_val_nl,
        "val_pp_char": pp_char_val_nl
    }
    results["exp2"] = exp2_results
    save_results()

exp2_results["n_layer"]["3"] = {
    "n_layer": 3,
    "num_params": results["baseline"]["num_params"],
    "train_time": results["baseline"]["train_time"],
    "val_pp_token": results["baseline"]["val_pp_token"],
    "val_pp_char": results["baseline"]["val_pp_char"]
}

# Hyperparameter 2: lr
for lr_val in [3e-4, 3e-3]:
    lr_key = str(lr_val)
    ckpt_path = f"models/gpt_exp2_lr{lr_val}.pt"
    if lr_key in exp2_results.get("lr", {}) and os.path.exists(ckpt_path) and not FORCE_RETRAIN:
        print(f"lr={lr_val} already completed.")
        continue

    print(f"\n--- Training lr={lr_val} ---")
    set_seed(SEED)
    model_lr = GPT(
        vocab_size=V_1000,
        n_embd=CPU_CONFIG["n_embd"],
        n_head=CPU_CONFIG["n_head"],
        n_layer=CPU_CONFIG["n_layer"],
        block_size=CPU_CONFIG["block_size"],
        dropout=CPU_CONFIG["dropout"]
    ).to(device)

    t0 = time.time()
    hist_lr = train(
        model_lr,
        train_data_1000,
        val_data=val_data_1000,
        max_steps=CPU_CONFIG["max_steps"],
        lr=lr_val,
        batch_size=CPU_CONFIG["batch_size"],
        eval_interval=200,
        device=device
    )
    t_train = time.time() - t0
    torch.save(model_lr.state_dict(), ckpt_path)

    print(f"Evaluating lr={lr_val}...")
    pp_val_lr, pp_char_val_lr = perplexity(model_lr, val_ids_1000, char_count=val_chars)

    exp2_results["lr"][lr_key] = {
        "lr": lr_val,
        "num_params": sum(p.numel() for p in model_lr.parameters()),
        "train_time": t_train,
        "val_pp_token": pp_val_lr,
        "val_pp_char": pp_char_val_lr
    }
    results["exp2"] = exp2_results
    save_results()

exp2_results["lr"]["0.001"] = {
    "lr": 0.001,
    "num_params": results["baseline"]["num_params"],
    "train_time": results["baseline"]["train_time"],
    "val_pp_token": results["baseline"]["val_pp_token"],
    "val_pp_char": results["baseline"]["val_pp_char"]
}
results["exp2"] = exp2_results
save_results()

_nl_keys = sorted(exp2_results["n_layer"].keys(), key=lambda k: exp2_results["n_layer"][k]["n_layer"])
_lr_keys = sorted(exp2_results["lr"].keys(), key=lambda k: exp2_results["lr"][k]["lr"])
plot_hparam_pair(
    nl_x=[exp2_results["n_layer"][k]["n_layer"] for k in _nl_keys],
    nl_y=[exp2_results["n_layer"][k]["val_pp_char"] for k in _nl_keys],
    lr_x=[exp2_results["lr"][k]["lr"] for k in _lr_keys],
    lr_y=[exp2_results["lr"][k]["val_pp_char"] for k in _lr_keys],
    save_path="models/exp2_hparams.png"
)

# ============================================================
# Task 4 - Experiment 3: Final Comparison Table
# ============================================================
print("\n=======================================================")
print("Task 4 - Experiment 3: Final Comparison (A2, A3, A4)")
print("=======================================================")

exp3_results = results.get("exp3", {})

# Count n-gram (cheap to (re)fit -- always fit it so `count_model` is
# available below for Task 5 generation, whether or not it was cached).
print("Fitting Count-based N-gram (n=3)...")
count_model = NGramLM(n=3, vocab_size=V_1000)
t0 = time.time()
count_model.fit(train_ids_1000)
t_count = time.time() - t0

if "count_ngram" not in exp3_results or FORCE_RETRAIN:
    total_counts = len(count_model.ngram_counts) + len(count_model.history_counts)

    print("Evaluating Count n-gram...")
    pp_test_count, pp_char_test_count = perplexity(count_model, test_ids_1000, char_count=test_chars)
    pp_wsj_count, pp_char_wsj_count = perplexity(count_model, wsj_ids_1000, char_count=wsj_chars)

    exp3_results["count_ngram"] = {
        "model": "Count n-gram (A2)",
        "test_pp_token": pp_test_count,
        "test_pp_char": pp_char_test_count,
        "wsj_pp_token": pp_wsj_count,
        "wsj_pp_char": pp_char_wsj_count,
        "params": total_counts,
        "param_label": f"{total_counts:,} counts",
        "train_time": t_count
    }
    results["exp3"] = exp3_results
    save_results()

# Neural n-gram: train once, checkpoint the weights, and reuse the same
# trained `neural_model` for Task 5 generation below (previously this was
# retrained a second time from scratch for the generation section).
neural_ckpt = "models/neural_ngram_k1000.pt"
set_seed(SEED)
neural_model = NeuralNGramLM(n=3, vocab_size=V_1000, n_embd=64, n_hidden=256).to(device)

if "neural_ngram" in exp3_results and os.path.exists(neural_ckpt) and not FORCE_RETRAIN:
    print("Loading neural n-gram from checkpoint...")
    neural_model.load_state_dict(torch.load(neural_ckpt, map_location=device))
    neural_final_train_loss = exp3_results["neural_ngram"].get("final_train_loss")
else:
    print("Training Neural N-gram (n=3, n_embd=64, n_hidden=256)...")
    t0 = time.time()
    neural_history, neural_final_train_loss = train_neural_ngram(
        neural_model,
        train_data_1000,
        val_data=val_data_1000,
        max_steps=2000,
        lr=1e-3,
        batch_size=64,
        eval_interval=200,
        device=device
    )
    t_neural = time.time() - t0
    torch.save(neural_model.state_dict(), neural_ckpt)

    neural_params = sum(p.numel() for p in neural_model.parameters())
    print("Evaluating Neural n-gram...")
    pp_test_neural, pp_char_test_neural = perplexity(neural_model, test_ids_1000, char_count=test_chars)
    pp_wsj_neural, pp_char_wsj_neural = perplexity(neural_model, wsj_ids_1000, char_count=wsj_chars)

    exp3_results["neural_ngram"] = {
        "model": "Neural n-gram (A3)",
        "test_pp_token": pp_test_neural,
        "test_pp_char": pp_char_test_neural,
        "wsj_pp_token": pp_wsj_neural,
        "wsj_pp_char": pp_char_wsj_neural,
        "params": neural_params,
        "param_label": f"{neural_params:,} parameters",
        "train_time": t_neural,
        "history": neural_history,
        "final_train_loss": neural_final_train_loss
    }
    results["exp3"] = exp3_results
    save_results()

# Task 3, Check 2: the GPT's validation loss must be below the neural
# n-gram's training loss at the same k, or something is wrong.
gpt_val_loss = results["baseline"]["history"]["val_loss"][-1]
print(f"\nCheck 2 -- GPT final validation loss: {gpt_val_loss:.4f}")
print(f"Check 2 -- Neural n-gram final training loss: {neural_final_train_loss:.4f}")
print(f"Check 2 passed (GPT val loss < neural n-gram train loss): "
      f"{gpt_val_loss < neural_final_train_loss}")

# GPT
exp3_results["gpt"] = {
    "model": "GPT (A4)",
    "test_pp_token": results["baseline"]["test_pp_token"],
    "test_pp_char": results["baseline"]["test_pp_char"],
    "wsj_pp_token": results["baseline"]["wsj_pp_token"],
    "wsj_pp_char": results["baseline"]["wsj_pp_char"],
    "params": results["baseline"]["num_params"],
    "param_label": f"{results['baseline']['num_params']:,} parameters",
    "train_time": results["baseline"]["train_time"]
}
results["exp3"] = exp3_results
save_results()

print("\nFinal comparison table:")
print(f"{'Model':<22}{'Test PP':>10}{'Test PP/char':>14}{'WSJ PP/char':>13}{'Params':>16}{'Train time (s)':>16}")
for key in ["count_ngram", "neural_ngram", "gpt"]:
    row = exp3_results[key]
    print(f"{row['model']:<22}{row['test_pp_token']:>10.3f}{row['test_pp_char']:>14.3f}"
          f"{row['wsj_pp_char']:>13.3f}{row['param_label']:>16}{row['train_time']:>16.1f}")

# ============================================================
# Task 5: Generation
# ============================================================
print("\n=======================================================")
print("Task 5: Generation and Model Comparison")
print("=======================================================")

prompts = [
    "shall i compare thee",
    "to be or not to be",
    "my love is"
]

gen_results = results.get("generation", {})

# NOTE: count_model and neural_model are already trained/loaded above
# (Experiment 3) -- they are reused here rather than retrained.

gpt_samples = {}
gpt_argmax = {}
eos_count = 0
total_samples = 0

for p_text in prompts:
    gpt_samples[p_text] = []
    gpt_argmax[p_text] = []

    for seed_i in range(10):
        text, stopped_by = generate(
            baseline_model,
            tok_1000,
            p_text,
            mode="sample",
            max_tokens=100,
            seed=seed_i
        )
        gpt_samples[p_text].append({"seed": seed_i, "text": text, "stopped_by": stopped_by})
        if stopped_by == "eos":
            eos_count += 1
        total_samples += 1

    for i in range(3):
        text, stopped_by = generate(
            baseline_model,
            tok_1000,
            p_text,
            mode="argmax",
            max_tokens=100,
            seed=i
        )
        gpt_argmax[p_text].append({"text": text, "stopped_by": stopped_by})

# Side-by-side comparison for the three prompts
side_by_side = {}
for p_text in prompts:
    txt_count, _ = generate(count_model, tok_1000, p_text, mode="sample", max_tokens=100, seed=0)
    txt_neural, _ = generate(neural_model, tok_1000, p_text, mode="sample", max_tokens=100, seed=0)
    txt_gpt = gpt_samples[p_text][0]["text"]
    side_by_side[p_text] = {
        "count": txt_count,
        "neural": txt_neural,
        "gpt": txt_gpt
    }
    print(f"\nPrompt: {p_text!r}")
    print(f"  count : {txt_count}")
    print(f"  neural: {txt_neural}")
    print(f"  gpt   : {txt_gpt}")

gen_results = {
    "samples": gpt_samples,
    "argmax": gpt_argmax,
    "side_by_side": side_by_side,
    "eos_count": eos_count,
    "total_samples": total_samples,
    "eos_percentage": (eos_count / total_samples) * 100
}
results["generation"] = gen_results
save_results()

total_run_time = time.time() - RUN_T0
results["run_meta"] = {"total_run_time_s": total_run_time, "device": device, "seed": SEED}
save_results()

print(f"\nAll experiments complete! Saved to {results_path}")
print(f"EOS stopped: {eos_count}/{total_samples} ({eos_count/total_samples*100:.1f}%)")
print(f"Total run time: {total_run_time:.1f} s on {device}")
