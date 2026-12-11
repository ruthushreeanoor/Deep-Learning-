# Program 4: Transformer encoder from scratch

**Task:** AG News classification (16,000 train / 7,600 test, 3 epochs).

**Implemented:** scaled dot-product attention, multi-head self-attention, sinusoidal positional encoding, encoder block, padding masks. The notebook checks attention against a NumPy reference and checks that padding does not change predictions.

**Extension:** learnable locality bias. Each head subtracts `softplus(λ) × |i − j|` from its attention scores.

## Results
| model | test_acc | macro_f1 | params | train_s | peak_gpu_MB |
|---|---|---|---|---|---|
| CNN baseline | 0.8896 | 0.8895 | 1330116 | 20.5 | N/A (CPU run) |
| BiGRU baseline | 0.8559 | 0.8555 | 1313220 | 51.2 | N/A (CPU run) |
| Transformer | 0.8783 | 0.8783 | 1347204 | 61.5 | N/A (CPU run) |
| Transformer + locality bias | 0.883 | 0.8831 | 1347212 | 61.5 | N/A (CPU run) |

GPU memory is recorded automatically when the notebook runs on a GPU (for example Colab T4). The saved run used a CPU.

![validation](outputs/validation_accuracy.png)

## Attention patterns
![standard](outputs/attention_standard.png)
![locality](outputs/attention_locality.png)

## Observations
- The CNN baseline is the most accurate and the fastest to train.
- The locality bias scored 0.5% above the plain Transformer with only 8 extra parameters, from one run.
- The learned strengths (`outputs/locality_strength.csv`) stayed close to their starting value of about 0.049. The gain therefore cannot be credited to the heads *learning* different ranges.
- Next steps: repeat over several seeds, try a fixed bias as a control, or use a higher learning rate for λ.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook notebook.ipynb
```
Or upload `notebook.ipynb` to Google Colab and choose *Run all*. The dataset downloads automatically.
