### Log-Kernel Attention

Pirion uses a learned log-kernel transformation to construct positive feature maps for linear attention.

The feature map begins with:

$$
\phi(x) = \operatorname{softplus}(x) + \epsilon
$$

The learned transformation operates in log space:

$$
\log \psi(x) = W\log \phi(x) + b
$$

To maintain numerical stability, the transformed values are clipped:

$$
\log \psi(x) =
\operatorname{clip}(W\log \phi(x)+b,-10,10)
$$

Equivalently, the transformation can be expressed as a learned multiplicative combination:

$$
\psi_j(x) =
e^{b_j}\prod_i \phi_i(x)^{W_{ij}}
$$

This positive feature map is then used in causal linear attention:

$$
S_t = \sum_{\tau \leq t}
\psi(k_\tau)v_\tau^\top
$$

$$
z_t = \sum_{\tau \leq t}\psi(k_\tau)
$$

$$
y_t =
\frac{\psi(q_t)^\top S_t}
{\psi(q_t)^\top z_t+\epsilon}
$$
