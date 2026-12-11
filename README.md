# Deep Learning Laboratory (24AM5PCDEL): AAT Programs

| No. | Program | Main result |
|---|---|---|
| 1 | [Multi-kernel CNN on AG News](01_multikernel_cnn_agnews) | Word CNN 87.8% clean; fusion + augmentation 88.6%; mean baseline 89.2% |
| 2 | [RNN and BPTT in NumPy](02_numpy_rnn_bptt) | 99.0% on spoken digits |
| 3 | [SimpleRNN, LSTM, GRU](03_rnn_lstm_gru) | Stacked LSTM 81.2% on SST-2 |
| 4 | [Transformer from scratch](04_transformer) | 88.3% with locality bias; CNN baseline 89.0% |

Each folder has `notebook.ipynb` (with saved outputs), `README.md` and `outputs/`.

## Setup
```bash
pip install -r requirements.txt
```
Results were produced on a CPU with TensorFlow 2.22. Numbers and timings vary slightly between machines.
