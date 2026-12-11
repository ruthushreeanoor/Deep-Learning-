# Program 3: SimpleRNN vs LSTM vs GRU

## A. Memory task (recall the first symbol after a delay; chance = 25%)
5 epochs for delay 10, 20 epochs otherwise.

| delay | cell | test_acc | params | train_s |
|---|---|---|---|---|
| 10 | SimpleRNN | 1.0 | 1348 | 2.6 |
| 10 | LSTM | 1.0 | 4996 | 5.2 |
| 10 | GRU | 1.0 | 3876 | 4.5 |
| 30 | SimpleRNN | 1.0 | 1348 | 7.6 |
| 30 | LSTM | 1.0 | 4996 | 9.7 |
| 30 | GRU | 1.0 | 3876 | 15.0 |
| 60 | SimpleRNN | 0.528 | 1348 | 9.7 |
| 60 | LSTM | 0.806 | 4996 | 14.8 |
| 60 | GRU | 1.0 | 3876 | 15.1 |
| 60 | LSTM (chrono init) | 1.0 | 4996 | 15.1 |

![memory](outputs/memory_task.png)

- All cells solve delays 10 and 30.
- At delay 60 SimpleRNN stalls near 53%, LSTM reaches about 81% and GRU 100%.
- The gated cells stay near chance for over 10 epochs before learning, so a short run would wrongly rank them last.
- Chrono initialisation of the LSTM gate biases solves delay 60 within a few epochs.

## B. Vanishing and exploding gradients
![gradient flow](outputs/gradient_flow.png)
![clipping](outputs/gradient_clipping.png)

- At initialisation all three standard cells show vanishing gradients, including LSTM and GRU. Gating helps once the gates are learned or initialised for long memory.
- The linear RNN with recurrent weight 1.2 × I has exploding gradients.
- Without clipping its loss becomes NaN after the first update (so that curve is barely visible). With global-norm clipping it trains.

## C. Sentiment classification (SST-2, 3 epochs)

| model | test_acc | macro_f1 | params | train_s |
|---|---|---|---|---|
| SimpleRNN | 0.7836 | 0.782 | 645473 | 10.3 |
| GRU | 0.8029 | 0.8029 | 656465 | 15.4 |
| LSTM | 0.8023 | 0.8018 | 661745 | 10.3 |
| LSTM (no masking) | 0.5146 | 0.4694 | 661745 | 10.3 |
| Stacked LSTM | 0.8116 | 0.8116 | 680369 | 20.5 |
| BiLSTM | 0.7985 | 0.7983 | 683489 | 20.5 |
| Stacked BiLSTM | 0.804 | 0.8035 | 739169 | 41.0 |

![comparison](outputs/sentiment_comparison.png)

- Masking matters most: the same LSTM scores 80.2% with it and 51.5% (about chance) without.
- Stacked LSTM is best (81.2%) at about twice the training time of one layer.
- Bidirectional layers gave no clear gain here. These are single runs, so gaps of about 1% are not conclusive.

## How to run
```bash
pip install -r ../requirements.txt
jupyter notebook notebook.ipynb
```
Or upload `notebook.ipynb` to Google Colab and choose *Run all*. The dataset downloads automatically.
