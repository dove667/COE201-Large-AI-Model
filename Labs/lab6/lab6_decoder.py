# Lab 6 Task 2: Transformer Decoder Block [30 points]

import torch
import torch.nn as nn


class FeedForwardNetwork(nn.Module):
    """Position-wise Feed-Forward Network.

    FFN(x) = ReLU(x W_1 + b_1) W_2 + b_2

    This is provided for you — use it as a sub-layer.
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.ffn(x)


class TransformerDecoderBlock(nn.Module):
    """
    Pre-LN Transformer Decoder Block with 3 sub-layers:
    1. Masked Self-Attention (causal)
    2. Cross-Attention (Q from decoder, K/V from encoder)
    3. Feed-Forward Network

    Each sub-layer uses Pre-LN residual connections:
        x = x + SubLayer(LayerNorm(x))

    This extends the Encoder Block by adding a Cross-Attention sub-layer.
    """

    def __init__(self, d_model, nhead, d_ff):
        """
        ### TODO: Initialize all layers

        You need (compare with the Encoder Block — what's new here?):
        1. self.self_attn: nn.MultiheadAttention(d_model, nhead, batch_first=True)
        2. self.cross_attn: nn.MultiheadAttention(d_model, nhead, batch_first=True)
        3. self.ffn: FeedForwardNetwork(d_model, d_ff)
        4. self.norm1, self.norm2, self.norm3: nn.LayerNorm(d_model)
        """
        super().__init__()
        # --- Your code starts here ---
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn = FeedForwardNetwork(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        # --- Your code ends here ---

    def forward(self, x, enc_output, tgt_mask=None, memory_mask=None):
        """
        Args:
            x: Target sequence, shape (batch, tgt_len, d_model)
            enc_output: Encoder output, shape (batch, src_len, d_model)
            tgt_mask: Causal mask for self-attention, shape (tgt_len, tgt_len)
            memory_mask: Optional mask for cross-attention

        Returns:
            Output tensor, shape (batch, tgt_len, d_model)

        ### TODO: Implement 3 sub-layers with Pre-LN residual connections
        Sub-layer 1: Masked Self-Attention
          - Apply norm1, then self_attn(norm_x, norm_x, norm_x, attn_mask=tgt_mask)
          - Add residual connection

        Sub-layer 2: Cross-Attention (the NEW sub-layer vs Encoder!)
          - Apply norm2, then cross_attn(query=norm_x, key=enc_output, value=enc_output)
          - Add residual connection

        Sub-layer 3: FFN
          - Apply norm3, then ffn(norm_x)
          - Add residual connection
        """
        # --- Your code starts here ---
        x_norm1 = self.norm1(x)
        attn_out, _ = self.self_attn(x_norm1, x_norm1, x_norm1, attn_mask=tgt_mask)
        x = x + attn_out

        # Sub-layer 2: Cross-Attention
        x_norm2 = self.norm2(x)
        cross_attn_out, _ = self.cross_attn(x_norm2, enc_output, enc_output)
        x = x + cross_attn_out

        # Sub-layer 3: Feed-Forward Network
        x_norm3 = self.norm3(x)
        ffn_out = self.ffn(x_norm3)
        x = x + ffn_out

        return x
        # --- Your code ends here ---


def main():
    print("Testing Task 2: Transformer Decoder Block")
    d_model, nhead, d_ff = 512, 8, 2048
    decoder_block = TransformerDecoderBlock(d_model, nhead, d_ff)

    tgt = torch.randn(2, 5, d_model)  # Target sequence
    memory = torch.randn(2, 10, d_model)  # Encoder output
    output = decoder_block(tgt, memory)
    print(f"Decoder Block output shape: {output.shape}")
    assert output.shape == tgt.shape, "Output shape mismatch!"
    print("Task 2 test passed!")


if __name__ == "__main__":
    main()
