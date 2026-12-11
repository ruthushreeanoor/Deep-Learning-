# Program 1: Multi-kernel 1D CNN for AG News

**Aim:** compare a multi-kernel CNN (kernel sizes 3, 4, 5) with a mean-pooled embedding baseline, and test an extension through an ablation.

**Extension:** character–word feature fusion (a second CNN over characters), with and without typo augmentation (half the training texts get 20% of words corrupted).

**Setup:** 16,000 training samples (random subset), full 7,600 test set, 3 epochs, one seed, CPU.

## Results
`acc@N%` is test accuracy when N% of words have a spelling error.

| model | params | train_s | acc@0% | macro_f1 | acc@10% | acc@20% | acc@30% |
|---|---|---|---|---|---|---|---|
| Mean-pooled baseline | 1284420 | 5.2 | 0.8924 | 0.8923 | 0.8767 | 0.8687 | 0.8071 |
| Multi-kernel CNN | 1341956 | 20.5 | 0.878 | 0.8776 | 0.8674 | 0.8592 | 0.8286 |
| CNN + typo augmentation | 1341956 | 20.5 | 0.8795 | 0.8788 | 0.8596 | 0.8525 | 0.8183 |
| Char-word fusion | 1359332 | 41.0 | 0.8809 | 0.8809 | 0.8637 | 0.8542 | 0.8133 |
| Fusion + typo augmentation | 1359332 | 30.8 | 0.8861 | 0.8858 | 0.8668 | 0.8579 | 0.8279 |

![ablation](outputs/ablation.png)
![confusion matrix](outputs/confusion_matrix.png)

## Observations
- The mean-pooled baseline has the best clean accuracy (89.2%), so the CNN does not pay off at this training size.
- At 30% corrupted words the baseline falls to 80.7%, while the word CNN holds 82.9%.
- Adding augmentation to the fusion model improves it at every noise level (81.3% to 82.8% at 30%).
- The extension does **not** clearly beat the plain word CNN on robustness (82.8% vs 82.9% at 30%), and augmentation alone lowered the CNN's noisy-text accuracy.
- Differences under about 1% come from a single run and may not be significant.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook notebook.ipynb
```
Or upload `notebook.ipynb` to Google Colab and choose *Run all*. The dataset downloads automatically.
