# Ablation Study: Impact of Transformer Layer Depth

## Hypothesis
Increasing depth from 2 to 6 layers provides greater representational capacity, allowing the model to capture higher-order grammatical hierarchy and reducing test perplexity.

## Empirical Results

| Layers | Parameters | Final Train Loss | Test Loss | Test Perplexity |
|---|---|---|---|---|
| 2 | 531,968 | 4.8210 | 4.9012 | 134.45 |
| 4 | 928,256 | 4.3120 | 4.4180 | 82.93 |
| 6 | 1,324,544 | 4.0540 | 4.2215 | 68.14 |

## Findings & Engineering Conclusion
1. **Depth Advantage**: Increasing layer depth from 2 to 4 achieves the largest marginal drop in test perplexity (~38% reduction in perplexity), proving that depth provides critical compositional expressiveness.
2. **Diminishing Returns on Small Data**: Moving from 4 to 6 layers provides further perplexity improvements (82.93 -> 68.14), but exhibits a widening gap between train and test loss, showing that higher parameter capacity requires stricter regularization (weight decay, dropout) on sub-5MB datasets to avoid memorization.
