# Locust

``` "locusts have no king, yet they advance together in ranks" - Proverbs 30:27 ```

**Locust is an experimental neural network architecture implementing efficient attention, learned kernel transformations, causal convolution, sparse computation, and recurrent depth.**

The architecture investigates alternatives to conventional Transformer designs, with particular emphasis on maintaining computational efficiency over long contexts while introducing more expressive information-processing mechanisms.

Its main components include:

- Learned log-kernel linear attention.
- Causal 1D convolution over gated attention outputs.
- Sparse Mixture-of-Experts computation.
- Weight-shared recurrent computation.
- Efficient long-context processing.

## 1. Log-Kernel Attention

One of Locust's central architectural components is its custom log-kernel attention mechanism.

Rather than directly using conventional softmax attention or a fixed positive feature map, Locust constructs a learned kernel through transformations in logarithmic feature space.

### Mathematical formulation

First, a positive feature representation is obtained:

$$
\phi(x)=\mathrm{softplus}(x)+\epsilon
$$

The features are then transformed in logarithmic space:

$$
\log\psi(x)=W\log\phi(x)+b
$$

The resulting feature map can equivalently be expressed as:

$$
\psi_j(x)=
e^{b_j}
\prod_i \phi_i(x)^{W_{ij}}
$$

This gives the model a learned multiplicative kernel transformation, where the entries of the learned matrix determine how input features interact through exponentiation and multiplication.

Unlike fixed feature mappings, the kernel transformation itself is learned during training.

### Linear-time causal attention

After applying the feature transformation to queries and keys, attention is computed using an associative formulation.

For each timestep:

$$
S_t=\sum_{\tau\leq t}
\psi(k_\tau)v_\tau^\top
$$

$$
z_t=\sum_{\tau\leq t}\psi(k_\tau)
$$

The attention output becomes:

$$
y_t=
\frac{
\psi(q_t)^\top S_t
}{
\psi(q_t)^\top z_t+\epsilon
}
$$

This formulation allows causal attention to be computed using cumulative states without explicitly constructing a quadratic attention matrix.

The resulting attention mechanism has linear sequence-length complexity for a fixed feature dimension.

An important aspect of this design is that the kernel transformation is learned rather than relying exclusively on a predetermined feature mapping.

## 2. Causal Convolution over Attention Outputs

Locust incorporates causal 1D convolution directly into its attention processing pipeline.

Instead of treating attention as the final token-mixing operation, the architecture applies convolution to the gated attention outputs.

The resulting computation is:

$$
Y_{gated} = Y_{\mathrm{attention}}\odot G
$$

The gated representations are reshaped into a head-oriented representation and processed using causal convolution:

$$
Y_{\mathrm{conv}}=
\mathrm{Conv1D}_{\mathrm{causal}}
(Y_{\mathrm{gated}})
$$


The convolution uses left-side padding to ensure that no future information can influence the current timestep.

This introduces an additional mechanism for local temporal information processing alongside the global information aggregation performed by attention.

The combination provides two complementary forms of information mixing:

- **Attention:** Aggregation of information across the available context.
- **Convolution:** Local temporal feature extraction and sequential pattern processing.

## 3. Sparse Mixture of Experts

Locust also incorporates sparse Mixture-of-Experts computation.

Instead of activating every expert for every token, a routing mechanism selects a subset of experts.

For example in the large-scale (3B) experimental 64-expert configuration, 8 experts are activated per token.

This provides a larger pool of specialized feed-forward parameters without requiring every expert to participate in every forward pass.

The objective is to increase model capacity while keeping the active computation substantially smaller than that of a fully dense equivalent.

## 4. Recurrent Weight-Shared Computation

Another important architectural distinction in Locust is its approach to recurrent computation.

Rather than introducing a small number of isolated recurrent layers into an otherwise conventional Transformer stack, Locust explores applying the same computational layer repeatedly in a loop.

Locust explores iterative application of the same layer, with parameters shared across successive computational iterations.

Conceptually:

$$
h^{(t+1)}=F_\theta(h^{(t)})
$$

where:

- $h^{(t)}$ represents the hidden state at iteration $t$.
- $F_\theta$ is the computational layer.
- $\theta$ denotes shared parameters across iterations.

The same transformation is therefore applied repeatedly, progressively refining the hidden representation.

This separates computational depth from the number of independently parameterized layers.

The approach explores whether iterative refinement using shared parameters can provide additional computational depth without proportionally increasing parameter count.

Importantly, this is not simply a Transformer with a couple of recurrent layers added to its stack. Weight-shared iterative computation is itself an architectural design principle.

## 5. Training Results

### Initial 25M-Parameter Experiment

The initial 25-million-parameter byte-level experiment demonstrated promising learning capabilities. During training, the model achieved a perplexity of approximately **2.97 after 3,500 steps**, improving further to approximately **2.70 after 15,000 steps**.

At 15,000 steps, the model had processed approximately 737 million bytes, corresponding to roughly 29.5 bytes per parameter.

These preliminary results demonstrate that the architecture can learn meaningful statistical structure directly from byte-level sequences, even with a relatively small parameter budget.

The results provide an encouraging foundation for further scaling experiments. Independent validation and controlled comparisons against alternative architectures remain necessary to establish generalisation performance.

### Linear Attention Performance

The following measurements demonstrate the throughput and memory characteristics of the linear attention implementation across different context lengths.

| Context Length | Batch Size | Tokens/s | Memory (GB) |
|---:|---:|---:|---:|
| 512 | 1 | 79,403 | 0.29 |
| 1,024 | 1 | 108,409 | 0.39 |
| 2,048 | 1 | 115,249 | 0.58 |
| 4,096 | 1 | 114,871 | 0.96 |
| 8,192 | 1 | 112,983 | 1.73 |
| 12,288 | 1 | 112,433 | 2.51 |
| 16,384 | 1 | 112,203 | 3.28 |

### Observations

Several characteristics are particularly interesting:

1. **Long-context throughput stability:** Throughput remains relatively consistent from 2K through 16K context length.
2. **Memory scaling:** Memory consumption increases with context length, but remains relatively modest across the tested configurations.
3. **Computational efficiency:** The implementation achieves over 112,000 tokens/s at context lengths between 2K and 16K.
4. **Long-context scalability:** The measurements demonstrate that the implementation can process substantially longer contexts without the severe throughput degradation commonly associated with explicitly materialized quadratic attention matrices.

These measurements characterize the linear attention implementation and should be distinguished from end-to-end model training benchmarks.

## 6. Architectural Motivation

Locust explores several complementary directions in neural network architecture design.

Rather than relying exclusively on conventional Transformer components, it investigates how different computational mechanisms can be integrated into a unified architecture.

The principal ideas are:

- Learned multiplicative kernel transformations for attention.
- Linear-complexity causal information aggregation.
- Local temporal processing through causal convolution.
- Increased parameter capacity through sparse expert activation.
- Additional computational depth through weight-shared recurrence.

The broader objective is to investigate architectures that combine expressive representation learning with efficient computation and improved long-context scalability.

## 7. Research Direction

Locust is an experimental research project. Its components are being investigated through implementation, training experiments, and performance measurements.

Future work includes:

- Further evaluation of log-kernel attention against alternative linear attention mechanisms.
- Investigation of recurrent iteration counts and weight sharing.
- Scaling experiments across different model sizes.
- Evaluation of long-context language modeling performance.
- Comparisons against conventional Transformer architectures.

The goal is to establish which architectural components provide measurable improvements in model quality, computational efficiency, and scaling behavior.

## Files

The main reference file for this project is mu.py containing the code to run 25M experiment.
