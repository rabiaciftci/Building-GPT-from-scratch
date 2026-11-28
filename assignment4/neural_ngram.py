import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralNGramLM(nn.Module):

    def __init__(self, n, vocab_size, n_embd=64, n_hidden=256):
        super().__init__()

        self.n = n
        self.V = vocab_size

        self.embedding = nn.Embedding(vocab_size, n_embd)

        self.fc1 = nn.Linear((n - 1) * n_embd, n_hidden)

        self.fc2 = nn.Linear(n_hidden, vocab_size)

    def forward(self, idx, targets=None):

        # idx shape: (B, n-1)
        x = self.embedding(idx)

        # x shape: (B, n-1, n_embd)

        B = x.shape[0]

        # flatten context embeddings
        x = x.view(B, -1)

        # hidden layer
        x = self.fc1(x)
        x = F.relu(x)

        # output layer
        logits = self.fc2(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def log_prob(self, token, context):
        self.eval()

        with torch.no_grad():
            context = list(context)

            
            if len(context) < self.n - 1:
                context = [0] * (self.n - 1 - len(context)) + context
            else:
                context = context[-(self.n - 1):]

            idx = torch.tensor(
                [context],
                dtype=torch.long,
                device=next(self.parameters()).device
            )

            logits, _ = self(idx)

            log_probs = F.log_softmax(logits, dim=-1)

            return log_probs[0, token].item()

    def next_token_log_probs(self, context):
        self.eval()

        with torch.no_grad():
            context = list(context)

            
            if len(context) < self.n - 1:
                context = [0] * (self.n - 1 - len(context)) + context
            else:
                context = context[-(self.n - 1):]

            idx = torch.tensor(
                [context],
                dtype=torch.long,
                device=next(self.parameters()).device
            )

            logits, _ = self(idx)

            log_probs = F.log_softmax(logits, dim=-1)

            return log_probs[0].cpu().numpy()


def get_ngram_batch(data, context_len, batch_size, device=None):
    """
    Draw `batch_size` random (context, next-token) pairs from a 1D tensor
    of token ids: context is `context_len` consecutive tokens, target is
    the single token right after it.
    """
    if device is None:
        device = data.device if isinstance(data, torch.Tensor) else "cpu"

    ix = torch.randint(len(data) - context_len, (batch_size,))
    x = torch.stack([data[i:i + context_len] for i in ix])
    y = torch.stack([data[i + context_len] for i in ix])
    return x.to(device), y.to(device)


def train_neural_ngram(
    model,
    train_data,
    val_data=None,
    max_steps=2000,
    lr=1e-3,
    batch_size=64,
    eval_interval=200,
    eval_iters=50,
    device=None
):
    """
    Train a NeuralNGramLM. Mirrors gpt.py's train() (same AdamW optimizer,
    same eval-loop structure with model.eval()/model.train() switching and
    @torch.no_grad()), so the two models are trained comparably and so this
    loop isn't re-implemented ad hoc at every call site.

    Returns
    -------
    history : dict with "steps", "train_loss", "val_loss", "final_train_loss"
    """
    if device is None:
        device = next(model.parameters()).device

    if isinstance(train_data, list):
        if len(train_data) > 0 and isinstance(train_data[0], list):
            train_data = torch.tensor(
                [tok for seq in train_data for tok in seq], dtype=torch.long
            )
        else:
            train_data = torch.tensor(train_data, dtype=torch.long)

    if val_data is not None and isinstance(val_data, list):
        if len(val_data) > 0 and isinstance(val_data[0], list):
            val_data = torch.tensor(
                [tok for seq in val_data for tok in seq], dtype=torch.long
            )
        else:
            val_data = torch.tensor(val_data, dtype=torch.long)

    context_len = model.n - 1

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split_name, data in [("train", train_data), ("val", val_data)]:
            if data is None:
                continue
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_ngram_batch(data, context_len, batch_size, device)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split_name] = losses.mean().item()
        model.train()
        return out

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    history = {"steps": [], "train_loss": [], "val_loss": []}
    final_train_loss = None

    for step in range(max_steps + 1):
        if val_data is not None and (step % eval_interval == 0 or step == max_steps):
            losses = estimate_loss()
            history["steps"].append(step)
            history["train_loss"].append(losses.get("train", 0.0))
            history["val_loss"].append(losses.get("val", 0.0))
            print(
                f"step {step:4d}: train loss {losses.get('train', 0.0):.4f}, "
                f"val loss {losses.get('val', 0.0):.4f}"
            )

        if step == max_steps:
            break

        xb, yb = get_ngram_batch(train_data, context_len, batch_size, device)
        logits, loss = model(xb, yb)
        final_train_loss = loss.item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    history["final_train_loss"] = final_train_loss
    return history, final_train_loss