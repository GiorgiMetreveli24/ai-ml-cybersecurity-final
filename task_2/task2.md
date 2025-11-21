# Transformer Networks and Their Use in Cybersecurity

Transformer networks are deep learning architectures designed to handle sequential data without using recurrence or convolutions. A Transformer layer is built around **self‑attention**: each token in the input sequence looks at every other token and learns how much attention to pay to it. Mathematically, each token is projected into three vectors: _query_ (Q), _key_ (K), and _value_ (V). Attention weights are computed from Q and K, and then used to combine the values V into a new representation. Several attention heads run in parallel (multi‑head attention), allowing the model to capture different types of relationships at the same time (for example, IP address relationships vs. action verbs in logs).

Unlike RNNs, Transformers process all tokens in parallel, which makes them highly scalable and efficient on modern hardware. Because the architecture itself does not know anything about word order, a **positional encoding** is added to the token embeddings. These encodings are often sinusoids of different frequencies, so that each position has a unique pattern, and the model can infer both absolute and relative positions by combining them.

In cybersecurity, Transformers can be applied wherever there are sequences with context:

- **Log anomaly detection** – modelling normal patterns of authentication events, process starts, and network connections, then flagging unusual sequences.
- **Phishing and spam detection** – analysing email subject, body, and headers, capturing subtle patterns like unusual sender domains combined with urgent language.
- **Threat intelligence processing** – turning unstructured reports into structured indicators of compromise.
- **URL and domain classification** – tokenising URLs into characters or sub‑words and learning which patterns tend to appear in malicious links.

Compared to traditional n‑gram models, Transformers can attend over long ranges and understand how distant events relate, such as a login from a new device followed by privilege escalation and data exfiltration.

---

## Visualising Self‑Attention

The figure below shows a toy attention matrix for a short security log message:

```text
"login failed from 10.0.0.5 root"
```

```

```
