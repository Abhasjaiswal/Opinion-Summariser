# Diagnostic Report: Threshold & Model Comparison

## Threshold Comparison (RoBERTa 3-class)

| Threshold | Neutral % | Positive % | Negative % |
|-----------|-----------|------------|------------|
| 0.60 | 41.8% | 40.1% | 18.1% |
| 0.75 | 53.8% | 34.1% | 12.1% |
| 0.90 | 72.7% | 24.7% | 2.6% |

### Summaries by Threshold

#### Threshold 0.60
- **Positive:** Case is nice and sharp looking. Case is an attractive investment in a long future with this phone. Great case for my phone. I was mostly pleased with the purchase.
- **Negative:** This case is terrible. It would cost me more to return this than I paid for it, so in the trash it's going. Decent product but costing scrapes off like crazy.

#### Threshold 0.75
- **Positive:** Case is nice and sharp looking. Case is an attractive investment in a long future with this phone. Great case for my phone. I was mostly pleased with the purchase.
- **Negative:** This case is terrible. It would cost me more to return this than I paid for it, so in the trash it's going. Decent product but costing scrapes off like crazy.

#### Threshold 0.90
- **Positive:** Case is nice and sharp looking. Case is an attractive investment in a long future with this phone. Great case for my phone. I was mostly pleased with the purchase.
- **Negative:** This case is terrible. It looks terrible because it is see through it is all nearly IMPOSSIBLE to take the case off. The case is OK, but very cheap, not awful case for protection.


## Model Comparison: RoBERTa 3-class vs DistilBERT SST-2

- **Total sentences compared:** 200.0
- **Agreement:** 107.0 (53.5%)
- **Disagreement:** 93.0 (46.5%)

### Disagreement Examples

| Sentence | RoBERTa | DistilBERT |
|----------|---------|------------|
| I bought this bc I thought it had the nice white background. | NEUTRAL (0.627) | POSITIVE (0.990) |
| Turns out it’s clear & since my phone is blue it doesn’t look anything like this. | NEUTRAL (0.518) | POSITIVE (0.637) |
| If I had known that I would have purchased something else. | NEUTRAL (0.515) | NEGATIVE (0.999) |
| I keep the spare in my medicine bag so hopefully I won’t lose it and my grandson can’t get to it and try to use it as a  | NEUTRAL (0.647) | NEGATIVE (0.991) |
| Took a lot of concentration and attention to detail and about an hour! | POSITIVE (0.678) | NEGATIVE (0.953) |