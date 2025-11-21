import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# 1. Toy self-attention map
# --------------------------
tokens = ["login", "failed", "from", "10.0.0.5", "root"]

# Manually specified attention weights (5x5 matrix)
attention = np.array([
    [0.30, 0.40, 0.10, 0.15, 0.05],  # login attends mostly to itself and "failed"
    [0.35, 0.25, 0.05, 0.25, 0.10],  # failed attends to login and IP
    [0.10, 0.10, 0.50, 0.25, 0.05],  # from attends to itself and IP
    [0.10, 0.15, 0.15, 0.40, 0.20],  # IP attends to many tokens
    [0.05, 0.10, 0.10, 0.35, 0.40],  # root attends to IP and itself
])

plt.figure()
plt.imshow(attention, interpolation="nearest")
plt.colorbar(label="attention weight")
plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
plt.yticks(range(len(tokens)), tokens)
plt.title("Toy self-attention heatmap")
plt.tight_layout()
plt.savefig("task_2/attention.png", dpi=200)

# --------------------------
# 2. Sinusoidal positional encodings
# --------------------------
def sinusoidal_positional_encoding(max_len: int, d_model: int) -> np.ndarray:
    """Compute sinusoidal positional encodings as in the original Transformer."""
    pe = np.zeros((max_len, d_model))
    position = np.arange(0, max_len).reshape(-1, 1)
    div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return pe

max_len = 20
d_model = 8
pe = sinusoidal_positional_encoding(max_len, d_model)

plt.figure()
for dim in range(4):  # plot first 4 dimensions
    plt.plot(pe[:max_len, dim], label=f"dim {dim}")
plt.xlabel("Position")
plt.ylabel("Encoding value")
plt.title("Sinusoidal positional encodings")
plt.legend()
plt.tight_layout()
plt.savefig("task_2/positional_encoding.png", dpi=200)

print("Saved attention.png and positional_encoding.png")
