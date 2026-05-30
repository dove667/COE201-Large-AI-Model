# Lab 6 Task 3: Implementing and Comparing RoPE [Bonus]

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import math

def get_sinusoidal_pe(max_len, d_model):
    """
    Compute sinusoidal positional encoding.
    
    ### TODO: Implement sinusoidal PE calculation 
    # Steps:
    # 1. Initialize a (max_len, d_model) zero tensor
    # 2. Compute the division term: exp(arange(0, d, 2) * -log(10000)/d)
    # 3. Apply sin to even indices and cos to odd indices
    # 4. Return as a numpy array
    """
    # --- Your code starts here ---
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # (max_len, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
    ) # (d_model/2,)
    pe[:, 0::2] = torch.sin(position * div_term) # (max_len, d_model/2)
    pe[:, 1::2] = torch.cos(position * div_term) # (max_len, d_model/2)
    pe = pe.unsqueeze(0)  # (1, max_len, d_model)
    return pe
    # --- Your code ends here ---

# def rotate_half(x):
#     """
#     奇偶换序，偶数取负
#     """
#     x_even = x[:, :, 0::2]
#     x_odd = x[:, :, 1::2]
#     x_rotated = torch.zeros_like(x)
#     x_rotated[:, :, 0::2] = -x_odd
#     x_rotated[:, :, 1::2] = x_even
#     return x_rotated

def get_rope_matrix(max_len, d_model, base=10000):
    """
    Construct the (max_len, d_model, d_model) block-diagonal rotation matrix.
    
    ### TODO: Implement the RoPE rotation matrix
    """
    # --- Your code starts here ---
    rope_matrix = torch.zeros(max_len, d_model, d_model)
    position = torch.arange(max_len, dtype=torch.float).unsqueeze(1) # (max_len, 1)
    theta = torch.exp(
        torch.arange(0, d_model, 2).float() * (-math.log(base) / d_model)
    ) # (d_model/2,)
    angles = position * theta # (max_len, d_model/2)

    for pos in range(max_len):
        for pair_idx in range(d_model // 2):
            cos_val = torch.cos(angles[pos, pair_idx])
            sin_val = torch.sin(angles[pos, pair_idx])
            row = 2 * pair_idx
            rope_matrix[pos, row, row] = cos_val
            rope_matrix[pos, row, row + 1] = -sin_val
            rope_matrix[pos, row + 1, row] = sin_val
            rope_matrix[pos, row + 1, row + 1] = cos_val

    return rope_matrix.numpy() # (max_len, d_model, d_model)
    # --- Your code ends here ---

def apply_rope_matrix(q, rope_matrix):
    """
    Apply RoPE rotation using pure matrix multiplication.
    Formula: q_rope = q @ R
    """
    # ### TODO: Implement apply_rope_matrix
    # --- Your code starts here ---
    _, seq_len, _ = q.shape
    rope_matrix = rope_matrix[:seq_len]  # (seq_len, d_model, d_model)
    q = q.unsqueeze(-2)  # (batch, seq_len, 1, d_model)
    rope_matrix = rope_matrix.unsqueeze(0)  # (1, seq_len, d_model, d_model)
    return (q @ rope_matrix).squeeze(-2)
    # --- Your code ends here ---

def main():
    print("Testing Bonus Task: Implementing and Comparing RoPE")
    # Reduced dimensions for easier analysis
    max_len = 50
    d_model = 64
    
    # 1. Get Sinusoidal PE
    sin_pe = get_sinusoidal_pe(max_len, d_model)
    
    # 2. Get RoPE rotation matrix
    rope_matrix = get_rope_matrix(max_len, d_model)
    
    if rope_matrix is None:
        print("Please implement get_rope_matrix() first.")
        return

    # 3. Test Rotation Logic
    print("Testing Rotation Logic...")
    q = torch.randn(1, max_len, d_model)
    q_rope = apply_rope_matrix(q, torch.from_numpy(rope_matrix).float())
    print(f"Applied RoPE to query, output shape: {q_rope.shape}")
    
    # 4. Plot Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    sin_pe_2d = sin_pe.squeeze(0).numpy()
    im1 = axes[0].pcolormesh(sin_pe_2d, cmap='RdBu')
    axes[0].set_title('Sinusoidal Positional Encoding')
    axes[0].set_xlabel('Dimension')
    axes[0].set_ylabel('Position')
    fig.colorbar(im1, ax=axes[0])
    
    # Plot the diagonals of the rotation matrix (which corresponds to the cosine values)
    rope_diag = np.diagonal(rope_matrix, axis1=1, axis2=2)
    im2 = axes[1].pcolormesh(rope_diag, cmap='RdBu')
    axes[1].set_title('RoPE Matrix Diagonals (Cosine values)')
    axes[1].set_xlabel('Dimension Pair Index')
    axes[1].set_ylabel('Position')
    fig.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    
    asset_dir = "assets"
    if not os.path.exists(asset_dir): os.makedirs(asset_dir)
    plt.savefig(os.path.join(asset_dir, 'pe_comparison.png'), dpi=300)
    print("Comparison plot saved to assets/pe_comparison.png")
    
    plt.show()

if __name__ == "__main__":
    main()
