import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoRALinear(nn.Module):
    """
    Problem 1: Weight-Decomposed Low-Rank Adaptation (DoRA) [35 points]
    
    DoRA decomposes the pre-trained weight into magnitude and direction.
    W' = m * (W_0 + B @ A) / ||W_0 + B @ A||_c
    """
    def __init__(self, original_linear: nn.Linear, r: int = 8, alpha: int = 8):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        self.scaling = alpha / r

        # 1. Freeze original weights
        self.weight = original_linear.weight
        self.weight.requires_grad_(False)
        self.bias = original_linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)

        ### TODO:
        # Initialize the LoRA directional matrices A and B with appropriate dimensions and distributions.
        # Then, compute the initial magnitude `m` from the pre-trained weights and register it as a learnable parameter.
        
        # --- Your code starts here ---
        self.A = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(r, self.in_features)))
        self.B = nn.Parameter(torch.zeros(self.out_features, r))

        with torch.no_grad():
            W_0 = self.weight # (out_features, in_features)
            m_init = torch.norm(W_0, p=2, dim=1, keepdim=True) # (out_features, 1)
        self.m = nn.Parameter(m_init)
        # --- Your code ends here ---

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ### TODO:
        # Construct the updated weight matrix W_prime by composing the directional 
        # component (which includes the LoRA adapter) and the learned magnitude.
        # Finally, perform the linear projection using W_prime.
        
        # --- Your code starts here ---
        V_prime = self.weight + (self.B @ self.A) * self.scaling # (out_features, in_features)
        V_prime_norm = F.normalize(V_prime, p=2, dim=1) # (out_features, in_features)
        W_prime = self.m * V_prime_norm # (out_features, in_features)
        return F.linear(x, W_prime, self.bias)
        # --- Your code ends here ---

def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

if __name__ == "__main__":
    print("=" * 60)
    print("Task 1: DoRA Layer implementation")
    print("=" * 60)

    torch.manual_seed(42)
    base_layer = nn.Linear(64, 128)
    
    # Wrap it
    dora_layer = DoRALinear(base_layer, r=8, alpha=8)
    
    total, trainable = count_parameters(dora_layer)
    print(f"Total params: {total}, Trainable params: {trainable}")
    
    # Forward pass
    x = torch.randn(4, 64)
    try:
        out = dora_layer(x)
        print(f"Forward output shape: {out.shape}")
    except NotImplementedError:
        print("[Skip] Not implemented.")
