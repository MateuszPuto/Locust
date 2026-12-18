import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

# =========================================================
# CONFIGURATION & HYPERPARAMETERS
# =========================================================
D_MODEL = 512             # Proven better performance than 384
N_HEADS = 8
NUM_LAYERS = 6            # Recurrence loops through the shared block
FF_DIM = 1024             # FFN / Expert hidden dimension
NUM_EXPERTS = 16          # Sparse MoE experts
TOP_K = 2                 # Top-2 routing
D_KERNEL = 32             # Log-kernel feature dimension
KERNEL_SIZE = 5           # 1D Conv kernel size
SEQ_LEN = 1024            # Context lengths
PHYSICAL_BATCH_SIZE = 6   # Balanced for VRAM & MoE router stability
ACCUMULATION_STEPS = 8    # Effective Batch Size = 6 * 8 = 48
MAX_STEPS = 100000
LEARNING_RATE = 3e-4
VOCAB_SIZE = 256
# =========================================================

# ---------------------------------------------------------
# Vectorized Log-Kernel Attention + Output Gating + Causal Conv
# ---------------------------------------------------------
class LogKernelAttentionWithConv(nn.Module):
    def __init__(self, d_model, n_heads, d_kernel=32, kernel_size=3, eps=1e-6):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_kernel = d_kernel
        self.kernel_size = kernel_size
        self.eps = eps

        self.q_proj = nn.Linear(d_model, n_heads * d_kernel)
        self.k_proj = nn.Linear(d_model, n_heads * d_kernel)
        self.v_proj = nn.Linear(d_model, d_model)

        # Content-dependent output gate projection
        self.gate_proj = nn.Linear(d_model, d_model)

        self.log_kernel = nn.Parameter(
            torch.eye(d_kernel).unsqueeze(0).repeat(n_heads, 1, 1)
        )
        self.log_bias = nn.Parameter(torch.zeros(n_heads, d_kernel))

        self.conv1d = nn.Conv1d(
            in_channels=self.head_dim,
            out_channels=self.head_dim,
            kernel_size=kernel_size,
            padding=0,
            groups=self.head_dim,
            bias=False
        )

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

        Q = self.feature_map(x, self.q_proj)
        K = self.feature_map(x, self.k_proj)
        V = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 1. Stable Vectorized Causal Linear Attention
        KV_outer = torch.einsum("bhtk,bhtd->bhtkd", K, V)
        S = torch.cumsum(KV_outer, dim=2)
        z = torch.cumsum(K, dim=2)

        numerator = torch.einsum("bhtk,bhtkd->bhtd", Q, S)
        denominator = torch.sum(Q * z, dim=-1, keepdim=True).clamp_min(self.eps)
        Y_linear = numerator / denominator

        # 2. Content-Dependent Output Gating
        gate = torch.sigmoid(self.gate_proj(x))
        gate = gate.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        Y_gated = Y_linear * gate

        # 3. Causal 1D Convolution over Gated Attention Outputs
        v_conv_in = Y_gated.reshape(B * self.n_heads, T, self.head_dim).transpose(1, 2)
        pad_size = self.kernel_size - 1
        v_conv_in_padded = F.pad(v_conv_in, (pad_size, 0))
        
        v_conv_out = self.conv1d(v_conv_in_padded)
        Y_conv = v_conv_out.transpose(1, 2).reshape(B, self.n_heads, T, self.head_dim)

        Y = Y_conv.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(Y)

# ---------------------------------------------------------
# SwiGLU Expert & Sparse MoE Top-K Feed-Forward Network
# ---------------------------------------------------------
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model, ff_dim):
        super().__init__()
        self.w1 = nn.Linear(d_model, ff_dim)
        self.w2 = nn.Linear(d_model, ff_dim)
        self.w3 = nn.Linear(ff_dim, d_model)

    def forward(self, x):
        gate = F.silu(self.w1(x))
        val = self.w2(x)
        return self.w3(gate * val)

class SparseMoESwiGLUFFN(nn.Module):
    def __init__(self, d_model, ff_dim, num_experts=4, top_k=2, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        
        self.experts = nn.ModuleList([SwiGLUExpert(d_model, ff_dim) for _ in range(num_experts)])
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.view(-1, C)
        
        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)
        
        routing_weights, selected_experts = torch.topk(router_probs, self.top_k, dim=-1)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        
        final_output = torch.zeros_like(x_flat)
        
        for i, expert in enumerate(self.experts):
            idx_tuple = torch.where(selected_experts == i)
            token_idx = idx_tuple[0]
            k_idx = idx_tuple[1]
            
            if token_idx.numel() == 0:
                continue
                
            expert_in = x_flat[token_idx]
            expert_out = expert(expert_in)
            
            weights = routing_weights[token_idx, k_idx].unsqueeze(1)
            final_output.index_add_(0, token_idx, expert_out * weights)
            
        return self.dropout(final_output.view(B, T, C))

# ---------------------------------------------------------
# Transformer Block (Shared across loops with Loop Modulation)
# ---------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, num_experts, top_k, d_kernel, kernel_size, num_layers, dropout=0.1):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = LogKernelAttentionWithConv(
            d_model=d_model,
            n_heads=n_heads,
            d_kernel=d_kernel,
            kernel_size=kernel_size
        )
        
        self.ln2 = nn.RMSNorm(d_model)
        self.ffn = SparseMoESwiGLUFFN(
            d_model=d_model,
            ff_dim=ff_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout
        )
        
        # Loop-specific modulation embedding (gives block awareness of depth step)
        self.loop_embeddings = nn.Parameter(torch.randn(num_layers, d_model) * 0.02)

    def forward(self, x, loop_idx):
        # Inject loop-specific modulation vector at the start of the block pass
        x = x + self.loop_embeddings[loop_idx].unsqueeze(0).unsqueeze(0)
        
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

# ---------------------------------------------------------
# Looped TinyLLM Wrapper
# ---------------------------------------------------------
class TinyLLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, ff_dim, num_experts, top_k, d_kernel, kernel_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.num_layers = num_layers
        
        self.block = TransformerBlock(
            d_model=d_model,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_experts=num_experts,
            top_k=top_k,
            d_kernel=d_kernel,
            kernel_size=kernel_size,
            num_layers=num_layers
        )
        
        self.ln_final = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for i in range(self.num_layers):
            x = self.block(x, loop_idx=i)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits

# ---------------------------------------------------------
# Training Loop with Gradient Accumulation & Dual Optimizers
# ---------------------------------------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = TinyLLM(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        d_kernel=D_KERNEL,
        kernel_size=KERNEL_SIZE
    ).to(device)
    
    model.load_state_dict(torch.load("fineweb_model.pt", map_location=device))
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")


    muon_params, other_params = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            muon_params.append(p)
        else:
            other_params.append(p)

    optimizer_muon = torch.optim.Muon(
        muon_params,
        lr=0.02,
        weight_decay=0.1,
        momentum=0.95,
    )

    optimizer_adamw = torch.optim.AdamW(
        other_params,
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    print("Loading FineWeb-Edu stream...")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).skip(5100 * PHYSICAL_BATCH_SIZE * ACCUMULATION_STEPS)

    model.train()
    optimizer_muon.zero_grad()
    optimizer_adamw.zero_grad()
    
    buffer = []
    steps = 5100
    micro_step = 0
    running_loss = 0.0

    for item in dataset:
        text_bytes = item["text"].encode("utf-8")
        if len(text_bytes) < SEQ_LEN + 1:
            continue
            
        tokens = torch.tensor(list(text_bytes[:SEQ_LEN + 1]), dtype=torch.long)
        buffer.append(tokens)

        if len(buffer) == PHYSICAL_BATCH_SIZE:
            batch = torch.stack(buffer).to(device)
            x_batch = batch[:, :-1]
            y_batch = batch[:, 1:]

            logits = model(x_batch)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y_batch.reshape(-1))
            
            loss = loss / ACCUMULATION_STEPS
            loss.backward()

            running_loss += (loss.item() * ACCUMULATION_STEPS)
            buffer = []
            micro_step += 1

            if micro_step % ACCUMULATION_STEPS == 0:
                optimizer_muon.step()
                optimizer_adamw.step()
                optimizer_muon.zero_grad()
                optimizer_adamw.zero_grad()

                steps += 1
                if steps % 100 == 0:
                    avg_loss = running_loss / (100 * ACCUMULATION_STEPS)
                    print(f"Step {steps}/{MAX_STEPS} | Average Loss: {avg_loss:.4f}")
                    running_loss = 0.0

                    torch.save(model.state_dict(), "fineweb_model.pt")


if __name__ == "__main__":
    _ = train()
