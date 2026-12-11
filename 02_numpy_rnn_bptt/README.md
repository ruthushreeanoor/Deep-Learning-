# Program 2: RNN and BPTT in NumPy

**Aim:** implement a basic RNN with backpropagation through time, verify the gradients, visualise hidden states and classify spoken digits.

**Data:** Free Spoken Digit Dataset (2,700 train / 300 test, official split). 13 MFCCs per 10 ms frame, computed in the notebook, padded to 80 frames and masked.

**Model:** 96 tanh units, masked mean of hidden states, softmax. Adam with gradient clipping (norm 5).

## Gradient check
```
Wxh: relative error = 7.19e-11
Whh: relative error = 7.61e-11
bh: relative error = 5.00e-11
Why: relative error = 6.09e-11
by: relative error = 1.16e-11
```

## Results
```
test accuracy: 0.9900
macro F1: 0.9900
parameters: 11530
training time (s): 46.0
```
![curves](outputs/training_curves.png)
![hidden states](outputs/hidden_states.png)
![confusion matrix](outputs/confusion_matrix.png)

## Observations
- Relative errors near 1e-11 show the analytical BPTT gradients match numerical ones.
- The probability plots show the prediction changing as more frames are read.
- The same speakers appear in train and test, so accuracy on a new speaker would likely be lower.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook notebook.ipynb
```
Or upload `notebook.ipynb` to Google Colab and choose *Run all*. The dataset downloads automatically.
