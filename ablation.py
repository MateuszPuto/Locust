import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

# =========================================================
# CONFIGURATION & HYPERPARAMETERS (Fast Ablation Setup)
# =========================================================
D_MODEL = 128
N_HEADS = 4
NUM_LAYERS = 4
FF_DIM = 512
D_KERNEL = 16
KERNEL_SIZE = 3
SEQ_LEN = 256
BATCH_SIZE = 8
MAX_STEPS = 1000    # Shortened for rapid ablation testing
LEARNING_RATE = 3.0e-4
# =========================================================


# ---------------------------------------------------------
# Modular Attention Block with Toggleable Conv & GNN
# ---------------------------------------------------------
class ModularAttention(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_kernel=16,
        kernel_size=3,
        use_conv=True,
        use_gnn=True,
        eps=1e-6,
    ):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_kernel = d_kernel
        self.kernel_size = kernel_size
        self.use_conv = use_conv
        self.use_gnn = use_gnn
        self.eps = eps

        self.q_proj = nn.Linear(d_model, n_heads * d_kernel)
        self.k_proj = nn.Linear(d_model, n_heads * d_kernel)
        self.v_proj = nn.Linear(d_model, d_model)

        self.log_kernel = nn.Parameter(
            torch.eye(d_kernel).unsqueeze(0).repeat(n_heads, 1, 1)
        )
        self.log_bias = nn.Parameter(torch.zeros(n_heads, d_kernel))

        # Causal 1D Convolution (only active if use_conv=True)
        if self.use_conv:
            self.conv1d = nn.Conv1d(
                in_channels=self.head_dim,
                out_channels=self.head_dim,
                kernel_size=kernel_size,
                padding=0,
                groups=self.head_dim,
                bias=False
            )

        # Cross-Head GNN via Standard Attention (only active if use_gnn=True)
        if self.use_gnn:
            self.head_q = nn.Linear(self.head_dim, self.head_dim, bias=False)
            self.head_k = nn.Linear(self.head_dim, self.head_dim, bias=False)
            self.head_v = nn.Linear(self.head_dim, self.head_dim, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)

    def feature_map(self, x, projection):
        B, T, _ = x.shape
        x = projection(x)
        x = x.view(B, T, self.n_heads, self.d_kernel).transpose(1, 2)

        phi = F.softplus(x) + self.eps
        log_phi = torch.log(phi)

        log_psi = torch.einsum("bhtk,hkj->bhtj", log_phi, self.log_kernel)
        log_psi = log_psi + self.log_bias[None, :, None, :]
        log_psi = torch.clamp(log_psi, -10.0, 10.0)

        return torch.exp(log_psi)

    def forward(self, x):
        B, T, _ = x.shape

        Q = self.feature_map(x, self.q_proj) # [B, H, T, K]
        K = self.feature_map(x, self.k_proj) # [B, H, T, K]
        V = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2) # [B, H, T, D_head]

        # Vectorized Causal Linear Attention (via Cumulative Sums)
        KV_outer = torch.einsum("bhtk,bhtd->bhtkd", K, V)
        S = torch.cumsum(KV_outer, dim=2) 
        z = torch.cumsum(K, dim=2)        

        numerator = torch.einsum("bhtk,bhtkd->bhtd", Q, S) 
        denominator = torch.sum(Q * z, dim=-1, keepdim=True).clamp_min(self.eps) 

        Y = numerator / denominator # [B, H, T, D_head]

        # Optional Causal 1D Convolution
        if self.use_conv:
            v_conv_in = Y.reshape(B * self.n_heads, T, self.head_dim).transpose(1, 2)
            pad_size = self.kernel_size - 1
            v_conv_in_padded = F.pad(v_conv_in, (pad_size, 0))
            v_conv_out = self.conv1d(v_conv_in_padded)
            Y = v_conv_out.transpose(1, 2).reshape(B, self.n_heads, T, self.head_dim)

        # Optional Cross-Head GNN Message Passing
        if self.use_gnn:
            head_features = Y.transpose(1, 2) # [B, T, H, head_dim]
            hq = self.head_q(head_features)
            hk = self.head_k(head_features)
            hv = self.head_v(head_features)

            head_scores = torch.matmul(hq, hk.transpose(-1, -2)) / (self.head_dim ** 0.5)
            head_attn_weights = F.softmax(head_scores, dim=-1)
            Y = torch.matmul(head_attn_weights, hv).transpose(1, 2) # Back to [B, H, T, D_head]

        # Final Projection
        Y = Y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(Y)


# ---------------------------------------------------------
# Transformer Block & TinyLLM
# ---------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, d_kernel, kernel_size, use_conv, use_gnn, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ModularAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_kernel=d_kernel,
            kernel_size=kernel_size,
            use_conv=use_conv,
            use_gnn=use_gnn
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class TinyLLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, ff_dim, d_kernel, kernel_size, use_conv, use_gnn):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_dim, d_kernel, kernel_size, use_conv, use_gnn)
            for _ in range(num_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x)


# ---------------------------------------------------------
# Training Runner for Ablation Study
# ---------------------------------------------------------
def train_variant(name, use_conv, use_gnn, dataloader_stream, tokenizer, device):
    print(f"\n==========================================")
    print(f"Training Variant: {name} (Conv: {use_conv}, GNN: {use_gnn})")
    print(f"==========================================")

    model = TinyLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        d_kernel=D_KERNEL,
        kernel_size=KERNEL_SIZE,
        use_conv=use_conv,
        use_gnn=use_gnn
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    buffer = []
    steps = 0
    running_loss = 0.0
    final_avg_loss = 0.0

    for item in dataloader_stream:
        tokens = tokenizer(
            item["text"],
            truncation=True,
            max_length=SEQ_LEN + 1,
            return_tensors="pt"
        )["input_ids"].squeeze(0)

        if len(tokens) == SEQ_LEN + 1:
            buffer.append(tokens)

        if len(buffer) == BATCH_SIZE:
            batch = torch.stack(buffer).to(device)
            x_batch = batch[:, :-1]
            y_batch = batch[:, 1:]

            logits = model(x_batch)
            loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), y_batch.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            steps += 1
            running_loss += loss.item()

            if steps % 250 == 0:
                avg_loss = running_loss / 250
                print(f"[{name}] Step {steps}/{MAX_STEPS} | Loss: {avg_loss:.4f}")
                running_loss = 0.0

            buffer = []
            if steps >= MAX_STEPS:
                final_avg_loss = running_loss / (MAX_STEPS % 250 or 250)
                break

    return model, final_avg_loss


def run_ablation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Define the 4 variants to test
    variants = {
        "A_Baseline (Pure Linear Attn)": {"use_conv": False, "use_gnn": False},
        "B_ConvOnly": {"use_conv": True, "use_gnn": False},
        "C_GNNOnly": {"use_conv": False, "use_gnn": True},
        "D_FullHybrid": {"use_conv": True, "use_gnn": True},
    }

    results = {}

    for name, config in variants.items():
        # Fresh data stream for each variant to ensure fair comparison
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        _, final_loss = train_variant(name, config["use_conv"], config["use_gnn"], dataset, tokenizer, device)
        results[name] = final_loss

    print("\n==========================================")
    print("FINAL ABLATION RESULTS (Step 1000 Loss)")
    print("==========================================")
    for name, loss in results.items():
        print(f"{name}: {loss:.4f}")
    print("==========================================")

if __name__ == "__main__":
    run_ablation()
