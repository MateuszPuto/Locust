import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import load_dataset
from transformers import AutoTokenizer


# ============================================================
# Log-Kernel Linear Attention
# ============================================================

class LogKernelAttention(nn.Module):

    def __init__(
        self,
        d_model,
        n_heads,
        d_kernel=32,
        eps=1e-6,
    ):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_kernel = d_kernel
        self.eps = eps

        self.q_proj = nn.Linear(
            d_model,
            n_heads * d_kernel,
        )

        self.k_proj = nn.Linear(
            d_model,
            n_heads * d_kernel,
        )

        self.v_proj = nn.Linear(
            d_model,
            d_model,
        )

        self.log_kernel = nn.Parameter(
            torch.eye(d_kernel)
            .unsqueeze(0)
            .repeat(n_heads, 1, 1)
        )

        self.log_bias = nn.Parameter(
            torch.zeros(
                n_heads,
                d_kernel,
            )
        )

        self.out_proj = nn.Linear(
            d_model,
            d_model,
        )

    def feature_map(
        self,
        x,
        projection,
    ):

        B, T, _ = x.shape

        x = projection(x)

        x = x.view(
            B,
            T,
            self.n_heads,
            self.d_kernel,
        )

        x = x.transpose(1, 2)

        # Positive feature
        phi = F.softplus(x) + self.eps

        # Log feature
        log_phi = torch.log(phi)

        # Learned transformation
        log_psi = torch.einsum(
            "bhtk,hkj->bhtj",
            log_phi,
            self.log_kernel,
        )

        log_psi = (
            log_psi
            + self.log_bias[
                None,
                :,
                None,
                :
            ]
        )

        # Numerical protection
        log_psi = torch.clamp(
            log_psi,
            -10.0,
            10.0,
        )

        return torch.exp(log_psi)

    def forward(self, x):

        B, T, _ = x.shape

        Q = self.feature_map(
            x,
            self.q_proj,
        )

        K = self.feature_map(
            x,
            self.k_proj,
        )

        V = self.v_proj(x)

        V = V.view(
            B,
            T,
            self.n_heads,
            self.head_dim,
        )

        V = V.transpose(1, 2)

        # ----------------------------------------------------
        # Causal linear attention
        #
        # S_t = sum_{j <= t} K_j V_j^T
        #
        # z_t = sum_{j <= t} K_j
        #
        # y_t = Q_t S_t / Q_t z_t
        # ----------------------------------------------------

        KV = (
            K.unsqueeze(-1)
            * V.unsqueeze(-2)
        )

        KV = torch.cumsum(
            KV,
            dim=2,
        )

        K_sum = torch.cumsum(
            K,
            dim=2,
        )

        numerator = torch.einsum(
            "bhtk,bhtkd->bhtd",
            Q,
            KV,
        )

        denominator = torch.sum(
            Q * K_sum,
            dim=-1,
            keepdim=True,
        )

        denominator = denominator.clamp_min(
            self.eps
        )

        Y = numerator / denominator

        Y = Y.transpose(
            1,
            2,
        ).contiguous()

        Y = Y.view(
            B,
            T,
            self.d_model,
        )

        return self.out_proj(Y)


# ============================================================
# Transformer Block
# ============================================================

class Block(nn.Module):

    def __init__(
        self,
        d_model,
        n_heads,
        d_kernel,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            d_model
        )

        self.norm2 = nn.LayerNorm(
            d_model
        )

        self.attn = LogKernelAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_kernel=d_kernel,
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                d_model,
                4 * d_model,
            ),
            nn.GELU(),
            nn.Linear(
                4 * d_model,
                d_model,
            ),
        )

    def forward(self, x):

        x = x + self.attn(
            self.norm1(x)
        )

        x = x + self.mlp(
            self.norm2(x)
        )

        return x


# ============================================================
# Language Model
# ============================================================

class Model(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_kernel=32,
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model,
        )

        self.blocks = nn.ModuleList([
            Block(
                d_model=d_model,
                n_heads=n_heads,
                d_kernel=d_kernel,
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(
            d_model
        )

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        # Weight tying
        self.lm_head.weight = (
            self.token_embedding.weight
        )

        self.max_seq_len = max_seq_len

    def forward(
        self,
        idx,
        targets=None,
    ):

        B, T = idx.shape

        assert T <= self.max_seq_len

        positions = torch.arange(
            T,
            device=idx.device,
        )

        x = (
            self.token_embedding(idx)
            + self.position_embedding(
                positions
            )[None]
        )

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        logits = self.lm_head(x)

        if targets is None:
            return logits

        loss = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1),
            ),
            targets.reshape(-1),
        )

        return loss


# ============================================================
# C4 Streaming Dataset
# ============================================================

def get_c4_stream(
    tokenizer,
    seq_len,
    split="train",
):

    dataset = load_dataset(
        "allenai/c4",
        "en",
        split=split,
        streaming=True,
    )

    token_buffer = []

    for example in dataset:

        text = example["text"]

        if not text:
            continue

        ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        token_buffer.extend(ids)

        while len(token_buffer) >= seq_len + 1:

            chunk = token_buffer[
                :seq_len + 1
            ]

            token_buffer = token_buffer[
                seq_len + 1:
            ]

            x = torch.tensor(
                chunk[:-1],
                dtype=torch.long,
            )

            y = torch.tensor(
                chunk[1:],
                dtype=torch.long,
            )

            yield x, y


# ============================================================
# Get Batch
# ============================================================

def get_batch(
    stream,
    batch_size,
    device,
):

    xs = []
    ys = []

    for _ in range(batch_size):

        x, y = next(stream)

        xs.append(x)
        ys.append(y)

    x = torch.stack(xs).to(
        device,
        non_blocking=True,
    )

    y = torch.stack(ys).to(
        device,
        non_blocking=True,
    )

    return x, y


# ============================================================
# Context-Length Benchmark
# ============================================================

@torch.no_grad()
def benchmark_context(
    model,
    tokenizer,
    device,
    seq_len,
    batch_size=1,
    warmup=10,
    steps=30,
):

    stream = get_c4_stream(
        tokenizer=tokenizer,
        seq_len=seq_len,
        split="train",
    )

    model.eval()

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    for _ in range(warmup):

        x, _ = get_batch(
            stream,
            batch_size,
            device,
        )

        _ = model(x)

    if device == "cuda":

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Timed benchmark
    # --------------------------------------------------------

    start = time.perf_counter()

    for _ in range(steps):

        x, _ = get_batch(
            stream,
            batch_size,
            device,
        )

        _ = model(x)

    if device == "cuda":

        torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - start
    )

    total_tokens = (
        steps
        * batch_size
        * seq_len
    )

    tokens_per_sec = (
        total_tokens
        / elapsed
    )

    if device == "cuda":

        memory_gb = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

    else:

        memory_gb = 0.0

    return (
        tokens_per_sec,
        memory_gb,
    )


# ============================================================
# Scaling Experiment
# ============================================================

def run_scaling_experiment(
    model,
    tokenizer,
    device,
):

    # Same batch size for every context.
    batch_size = 1

    context_lengths = [
        512,
        1024,
        2048,
        4096,
        8192,
        12288,
        16384,
        32768,
        65536,
        
        ]

    results = []

    print()
    print("=" * 70)
    print("LOG-KERNEL CONTEXT SCALING")
    print("=" * 70)

    for seq_len in context_lengths:

        print()
        print(
            f"context={seq_len} "
            f"batch={batch_size}"
        )

        try:

            tokens_per_sec, memory_gb = (
                benchmark_context(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    seq_len=seq_len,
                    batch_size=batch_size,
                    warmup=10,
                    steps=30,
                )
            )

            print(
                f"tokens/sec: "
                f"{tokens_per_sec:,.0f}"
            )

            print(
                f"peak GPU memory: "
                f"{memory_gb:.2f} GB"
            )

            results.append(
                (
                    seq_len,
                    batch_size,
                    tokens_per_sec,
                    memory_gb,
                )
            )

        except RuntimeError as e:

            if "out of memory" in str(e).lower():

                print("OOM")

                if device == "cuda":
                    torch.cuda.empty_cache()

                continue

            raise

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(
        f"{'Context':>10} "
        f"{'Batch':>8} "
        f"{'Tokens/s':>14} "
        f"{'Memory GB':>12}"
    )

    print("-" * 50)

    for (
        seq_len,
        batch_size,
        tokens_per_sec,
        memory_gb,
    ) in results:

        print(
            f"{seq_len:10d} "
            f"{batch_size:8d} "
            f"{tokens_per_sec:14,.0f} "
            f"{memory_gb:12.2f}"
        )

    return results


# ============================================================
# Main
# ============================================================

def main():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("device:", device)

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    d_model = 256
    n_layers = 4
    n_heads = 4
    d_kernel = 32

    # 16K maximum context
    max_seq_len = 131072

    print()
    print("Model")
    print("---------------------------")
    print("d_model:", d_model)
    print("layers:", n_layers)
    print("heads:", n_heads)
    print("d_kernel:", d_kernel)
    print("max context:", max_seq_len)

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2"
    )

    vocab_size = len(tokenizer)

    print(
        "vocab size:",
        vocab_size,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = Model(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_kernel=d_kernel,
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"parameters: "
        f"{parameters / 1e6:.2f}M"
    )

    # --------------------------------------------------------
    # Run scaling experiment
    # --------------------------------------------------------

    results = run_scaling_experiment(
        model=model,
        tokenizer=tokenizer,
        device=device,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    with open(
        "logkernel_scaling.txt",
        "w",
    ) as f:

        for row in results:

            f.write(
                " ".join(
                    str(x)
                    for x in row
                )
                + "\n"
            )

    print()
    print(
        "saved results to "
        "logkernel_scaling.txt"
    )


if __name__ == "__main__":
    main()
