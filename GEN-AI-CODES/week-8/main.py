"""Implement scaled dot-product attention and multi-head attention in PyTorch."""

import math

import torch
from torch import nn


def scaled_dot_product_attention(query, key, value, causal=False):
    """Compute attention over tensors shaped (..., sequence, feature).

    Args:
        query: Tensor shaped (..., query_length, head_dim).
        key: Tensor shaped (..., key_length, head_dim).
        value: Tensor shaped (..., key_length, value_dim).
        causal: If true, mask future positions. Causal self-attention requires
            equal query and key sequence lengths.

    Returns:
        A pair of (attention output, attention weights).
    """
    if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
        raise ValueError("Query, key, and value must have at least 2 dimensions.")
    if query.size(-1) != key.size(-1):
        raise ValueError("Query and key feature dimensions must match.")
    if key.size(-2) != value.size(-2):
        raise ValueError("Key and value sequence lengths must match.")

    scores = torch.matmul(query, key.transpose(-2, -1))
    scores = scores / math.sqrt(query.size(-1))

    if causal:
        query_length = query.size(-2)
        key_length = key.size(-2)
        if query_length != key_length:
            raise ValueError(
                "Causal self-attention requires equal query and key lengths."
            )
        future_positions = torch.triu(
            torch.ones(
                query_length,
                key_length,
                dtype=torch.bool,
                device=query.device,
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(future_positions, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, value)
    return output, weights


class MultiHeadAttention(nn.Module):
    """Self-attention layer with learned query, key, value, and output maps."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if embed_dim <= 0 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be positive and divisible by num_heads.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query_projection = nn.Linear(embed_dim, embed_dim)
        self.key_projection = nn.Linear(embed_dim, embed_dim)
        self.value_projection = nn.Linear(embed_dim, embed_dim)
        self.output_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, inputs, causal=False):
        if inputs.ndim != 3:
            raise ValueError("inputs must have shape (batch, sequence, embed_dim).")
        batch_size, sequence_length, embed_dim = inputs.shape
        if embed_dim != self.embed_dim:
            raise ValueError(
                f"Expected embedding size {self.embed_dim}, got {embed_dim}."
            )

        def split_heads(projected):
            return projected.reshape(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query = split_heads(self.query_projection(inputs))
        key = split_heads(self.key_projection(inputs))
        value = split_heads(self.value_projection(inputs))

        attended, weights = scaled_dot_product_attention(
            query, key, value, causal=causal
        )
        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, self.embed_dim
        )
        return self.output_projection(attended), weights


def main():
    torch.manual_seed(7)

    query = torch.randn(1, 3, 4)
    key = torch.randn(1, 3, 4)
    value = torch.randn(1, 3, 4)
    output, weights = scaled_dot_product_attention(query, key, value)

    print("Scaled Dot-Product Attention")
    print("Query shape:", tuple(query.shape))
    print("Key shape:", tuple(key.shape))
    print("Value shape:", tuple(value.shape))
    print("Attention weights shape:", tuple(weights.shape))
    print("Output shape:", tuple(output.shape))
    print("Attention weights:\n", weights)
    print("Output:\n", output)

    embed_dim = 8
    num_heads = 2
    inputs = torch.randn(1, 3, embed_dim)
    attention = MultiHeadAttention(embed_dim, num_heads)
    mha_output, mha_weights = attention(inputs, causal=True)

    print("\nMulti-Head Causal Attention")
    print("Input shape:", tuple(inputs.shape))
    print("Number of heads:", num_heads)
    print("Attention weights shape:", tuple(mha_weights.shape))
    print("Output shape:", tuple(mha_output.shape))
    print("Output:\n", mha_output)


if __name__ == "__main__":
    main()
