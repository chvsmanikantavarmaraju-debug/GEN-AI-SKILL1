"""Visualize and compare attention weights from BERT and GPT-2."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


def clean(token):
    """Convert GPT-2's visible whitespace markers to readable characters."""
    return token.replace("Ġ", " ").replace("Ċ", "\\n")


def get_attention(model_name, text, add_gpt2_bos=True):
    """Load a pretrained model and return its tokens and attention weights."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        output_attentions=True,
        attn_implementation="eager",
    ).eval()

    encoded = tokenizer(text, return_tensors="pt")

    # GPT-2 has no CLS token; explicitly prepend its beginning/end token so
    # the first-position attention can be inspected as a possible sink.
    if "gpt2" in model_name.lower() and add_gpt2_bos:
        bos = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long)
        encoded["input_ids"] = torch.cat((bos, encoded["input_ids"]), dim=1)
        encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])

    with torch.inference_mode():
        output = model(**encoded)

    token_ids = encoded["input_ids"][0]
    tokens = [clean(token) for token in tokenizer.convert_ids_to_tokens(token_ids)]
    # Each layer is [batch, heads, query_length, key_length].
    attention = torch.stack(output.attentions, dim=0).squeeze(1).cpu().numpy()
    return tokens, attention


def validate_indices(attention, layer, head, model_label):
    if not 0 <= layer < attention.shape[0]:
        raise ValueError(
            f"Layer {layer} is out of range for {model_label}; "
            f"choose 0 through {attention.shape[0] - 1}."
        )
    if not 0 <= head < attention.shape[1]:
        raise ValueError(
            f"Head {head} is out of range for {model_label}; "
            f"choose 0 through {attention.shape[1] - 1}."
        )


def plot_head(tokens, attention, layer, head, title, ax=None):
    """Draw one attention heatmap for a selected layer and head."""
    create_figure = ax is None
    if create_figure:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(attention[layer, head], cmap="viridis")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_title(f"{title} L{layer} H{head}", fontsize=9)

    if create_figure:
        plt.tight_layout()
    return ax


def plot_layer_grid(tokens, attention, layer, title, filename):
    """Save every attention head in a selected layer as a grid."""
    heads = attention.shape[1]
    rows = int(np.ceil(heads / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(16, 4 * rows), squeeze=False)
    for head, ax in enumerate(axes.flat):
        if head < heads:
            plot_head(tokens, attention, layer, head, title, ax)
        else:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=130)
    plt.close(fig)


def plot_layer_mean(tokens, attention, title, filename):
    """Save one heatmap per layer, averaging attention across its heads."""
    layers = attention.shape[0]
    rows = int(np.ceil(layers / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(16, 4 * rows), squeeze=False)
    for layer, ax in enumerate(axes.flat):
        if layer < layers:
            ax.imshow(attention[layer].mean(axis=0), cmap="viridis")
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=90, fontsize=6)
            ax.set_yticks(range(len(tokens)))
            ax.set_yticklabels(tokens, fontsize=6)
            ax.set_title(f"{title} layer {layer} (mean of heads)", fontsize=9)
        else:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=130)
    plt.close(fig)


def causal_check(attention):
    """Return attention mass above the diagonal (future-token attention)."""
    sequence_length = attention.shape[-1]
    upper_triangle = np.triu(np.ones((sequence_length, sequence_length)), k=1)
    return float((attention * upper_triangle).sum() / attention.sum())


def first_token_share(attention):
    """Return each layer's average attention share to the first token."""
    return attention[..., 0].mean(axis=(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        default="The cat sat on the mat because it was tired.",
        help="Sentence to tokenize and analyze.",
    )
    parser.add_argument("--layer", type=int, default=5, help="Layer index to plot.")
    parser.add_argument("--head", type=int, default=3, help="Head index to plot.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    for model_name, label in (("bert-base-uncased", "BERT"), ("gpt2", "GPT-2")):
        tokens, attention = get_attention(model_name, args.text)
        validate_indices(attention, args.layer, args.head, label)
        results[label] = (tokens, attention)

        print(f"{label}: tokens={tokens}  attention shape={attention.shape}")
        print(f"  mass above diagonal: {causal_check(attention):.4f}")
        print(
            "  mean attention to first token per layer: "
            f"{np.round(first_token_share(attention), 3)}"
        )

        token_index = next(
            (index for index, token in enumerate(tokens)
             if token.strip().lower() == "it"),
            None,
        )
        if token_index is None:
            print("  The selected text has no standalone 'it' token to inspect.")
        else:
            print("  Attention from 'it' to each token:")
            for token, weight in zip(tokens, attention[args.layer, args.head, token_index]):
                print(f"    {token:15s} {weight:.3f}")

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_head(tokens, attention, args.layer, args.head, label, ax)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{label}_single_head.png", dpi=130)
        plt.close(fig)

        plot_layer_grid(
            tokens,
            attention,
            args.layer,
            label,
            f"{label}_layer{args.layer}_all_heads.png",
        )
        plot_layer_mean(tokens, attention, label, f"{label}_mean_per_layer.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (label, (tokens, attention)) in zip(axes, results.items()):
        plot_head(tokens, attention, args.layer, args.head, label, ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "side_by_side.png", dpi=130)
    plt.close(fig)
    print(f"Saved figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
