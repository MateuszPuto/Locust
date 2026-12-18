import torch
import torch.nn.functional as F

# Import your configuration and model classes from your training script 
from mu import (
    TinyLLM,
    D_MODEL,
    N_HEADS,
    NUM_LAYERS,
    FF_DIM,
    D_KERNEL,
    KERNEL_SIZE,
    SEQ_LEN,
    NUM_EXPERTS,
    TOP_K,
)

CHECKPOINT_PATH = "fineweb_model.pt"

class ByteTokenizer:
    """A lightweight byte-level tokenizer for raw UTF-8 bytes (vocab size = 256)."""
    def __init__(self):
        self.vocab_size = 256
        self.pad_token_id = None
        self.eos_token_id = None

    def __call__(self, text, return_tensors="pt"):
        if isinstance(text, list):
            text = text[0]
        # Convert string to UTF-8 byte integers (0-255)
        ids = list(text.encode("utf-8"))
        
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, token_ids, skip_special_tokens=True):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        
        # Handle batch dimension if present
        if isinstance(token_ids, list) and len(token_ids) > 0 and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        
        # Filter valid byte range and decode back to string safely
        valid_bytes = bytes([t for t in token_ids if 0 <= t < 256])
        return valid_bytes.decode("utf-8", errors="replace")


@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_new_tokens=50, temperature=0.8, top_k=50, device="cpu"):
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)

    for _ in range(max_new_tokens):
        # Keep context within SEQ_LEN bounds
        cond_ids = input_ids[:, -SEQ_LEN:]
        
        logits = model(cond_ids)
        next_token_logits = logits[:, -1, :] / temperature

        # Top-K filtering for sampling stability
        if top_k is not None:
            values, _ = torch.topk(next_token_logits, top_k)
            next_token_logits[next_token_logits < values[:, [-1]]] = -float("Inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat((input_ids, next_token), dim=1)

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize the byte-level tokenizer (vocab_size = 256)
    tokenizer = ByteTokenizer()

    # 1. Initialize model structure using the exact training parameters
    model = TinyLLM(
        vocab_size=tokenizer.vocab_size,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        d_kernel=D_KERNEL,
        kernel_size=KERNEL_SIZE
    ).to(device)

    # 2. Load the saved checkpoint weights
    print(f"Loading checkpoint from {CHECKPOINT_PATH}...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    print("Checkpoint loaded successfully!\n")

    # 3. Define prompt and generate
    prompt = "The most important thing to remember when cooking pasta is"
    print(f"Prompt: '{prompt}'\nGenerating...")
    
    generated_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=500,
        temperature=0.7,
        top_k=50,
        device=device
    )
    
    print("\n--- Generated Output ---")
    print(generated_text)
