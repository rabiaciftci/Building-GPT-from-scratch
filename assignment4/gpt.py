import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2, -1)
        wei = wei * (k.shape[-1] ** -0.5)

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)

        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size)
            for _ in range(n_head)
        ])

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        x = self.proj(x)
        x = self.dropout(x)

        return x


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(
            n_embd,
            n_head,
            block_size,
            dropout
        )

        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(
            n_embd,
            dropout
        )

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x


class ContextOrder(int):
    """
    Helper for model.n to integrate seamlessly with evaluation.py
    from Assignment 2 without rewriting perplexity or generate.
    - When checking leading BOS tokens (i < n - 1), acts as 3 (skips 2 BOS).
    - When computing history context window (start = max(0, i - (n - 1))),
      allows history up to block_size tokens.
    - When generating, prepends 2 BOS and takes context up to block_size.
    """
    def __new__(cls, val=3, block_size=64):
        obj = super().__new__(cls, val)
        obj.block_size = block_size
        return obj

    def __sub__(self, other):
        if other == 1:
            return NMinusOne(2, self.block_size)
        return int(self) - other

    def __rsub__(self, other):
        return other - int(self)


class NMinusOne(int):
    def __new__(cls, val=2, block_size=64):
        obj = super().__new__(cls, val)
        obj.block_size = block_size
        return obj

    def __gt__(self, other):
        # 'if i < n - 1' -> (n - 1).__gt__(i) -> True if other < 2
        return other < 2

    def __rsub__(self, other):
        # 'start = max(0, i - (n - 1))' -> want start = max(0, i - block_size)
        return other - self.block_size

    def __neg__(self):
        # 'ctx = context_full[-(model.n - 1):]' -> want last block_size tokens
        return -self.block_size


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd=128,
        n_head=4,
        n_layer=3,
        block_size=64,
        dropout=0.1
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout_rate = dropout

        # Order n helper for compatibility with evaluation.py
        self.n = ContextOrder(3, block_size)

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, C)

        x = tok_emb + pos_emb  # (B, T, C)
        x = self.blocks(x)     # (B, T, C)
        x = self.ln_f(x)       # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def next_token_log_probs(self, context):
        self.eval()
        device = next(self.parameters()).device

        context = list(context)
        if len(context) > self.block_size:
            context = context[-self.block_size:]

        if len(context) == 0:
            idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        else:
            idx = torch.tensor([context], dtype=torch.long, device=device)

        logits, _ = self(idx)
        last_logits = logits[0, -1, :]
        log_probs = F.log_softmax(last_logits, dim=-1)

        return log_probs.cpu().numpy()

    @torch.no_grad()
    def log_prob(self, token, context):
        self.eval()
        device = next(self.parameters()).device

        context = list(context)
        if len(context) > self.block_size:
            context = context[-self.block_size:]

        if len(context) == 0:
            idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        else:
            idx = torch.tensor([context], dtype=torch.long, device=device)

        logits, _ = self(idx)
        last_logits = logits[0, -1, :]
        logp = last_logits[token] - torch.logsumexp(last_logits, dim=-1)

        return logp.item()


def get_batch(data, block_size, batch_size, device=None):
    """
    Task 1: draw `batch_size` random windows of `block_size` tokens from a
    1D tensor of token ids.

    Returns
    -------
    x, y : LongTensor of shape (batch_size, block_size)
        y is x shifted one position to the right, so y[b, t] is the target
        for x[b, t] (i.e. y[b, t] == x[b, t + 1] for the overlapping part).
        One block of `block_size` tokens is therefore `block_size` training
        examples, not one.
    """
    if device is None:
        device = data.device if isinstance(data, torch.Tensor) else "cpu"

    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def train(
    model,
    train_data,
    val_data=None,
    max_steps=2000,
    lr=1e-3,
    batch_size=32,
    eval_interval=200,
    eval_iters=50,
    device=None
):
    if device is None:
        device = next(model.parameters()).device

    # Ensure train_data is a 1D tensor
    if isinstance(train_data, list):
        if len(train_data) > 0 and isinstance(train_data[0], list):
            train_data = torch.tensor(
                [tok for seq in train_data for tok in seq],
                dtype=torch.long
            )
        else:
            train_data = torch.tensor(train_data, dtype=torch.long)

    if val_data is not None and isinstance(val_data, list):
        if len(val_data) > 0 and isinstance(val_data[0], list):
            val_data = torch.tensor(
                [tok for seq in val_data for tok in seq],
                dtype=torch.long
            )
        else:
            val_data = torch.tensor(val_data, dtype=torch.long)

    block_size = model.block_size

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split_name, data in [("train", train_data), ("val", val_data)]:
            if data is None:
                continue
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(data, block_size, batch_size, device)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split_name] = losses.mean().item()
        model.train()
        return out

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    history = {
        "steps": [],
        "train_loss": [],
        "val_loss": []
    }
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

        xb, yb = get_batch(train_data, block_size, batch_size, device)
        logits, loss = model(xb, yb)
        final_train_loss = loss.item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    history["final_train_loss"] = final_train_loss
    return history