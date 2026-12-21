# Remaining Useful Life (RUL) Prediction with LSTM — NASA C-MAPSS FD001

A deep-learning project for **predictive maintenance** that estimates the Remaining Useful Life (RUL) of aircraft turbofan engines from multivariate sensor time-series data. This repository focuses on the **FD001 subset** of the NASA C-MAPSS benchmark.

The model learns temporal patterns in engine sensor readings and predicts how many operating cycles remain before an engine reaches failure.

## Results at a glance

The best configuration selected during validation achieved the following results:

| Evaluation split | Evaluation target | RMSE (cycles) |
|---|---|---:|
| Validation (all windows, 20 engines) | Piecewise-linear RUL, capped at 125 | **11.48** |
| Test (100 engines) | True RUL capped at 125 | **14.08** |
| Test (100 engines) | Raw, uncapped true RUL | **15.60** |

**Best validation configuration**

| Hyperparameter | Value |
|---|---:|
| Sequence window | 50 cycles |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |

> Results are from a CPU run with a single random seed and a maximum of 30 epochs. RMSE is reported in operating cycles. The capped and raw test metrics use different target definitions, so compare them only with that distinction in mind.

See [results.png](results.png) for the recorded results visualization.

## Problem statement

In predictive maintenance, the goal is to estimate the remaining useful life of a machine before it fails. For the C-MAPSS turbofan dataset, each engine is represented by a sequence of operating cycles and sensor measurements. The task is to use the observed history to estimate its RUL.

This is a **regression** problem: the model outputs a continuous RUL estimate in cycles.

## Dataset: NASA C-MAPSS FD001

FD001 contains:

- 100 training engine trajectories.
- 100 test engine trajectories.
- One operating condition.
- One fault mode.

The training trajectories run from the beginning of each engine's life until failure. Test trajectories stop before failure, and the model predicts RUL from the available history.

Place the dataset files where the training script expects them. If you are using Google Colab, upload the dataset archive and extract it before running training.

## Methodology

### 1. Data preparation

- Load the FD001 training and test time-series data.
- Remove constant sensor channels, which do not provide useful variation for learning.
- Construct the RUL regression target using a piecewise-linear target capped at **125 cycles**.
- Generate fixed-length sequences using a sliding window of **50 cycles** for the selected configuration.
- Fit the feature scaler using training engines only, then apply the fitted transformation to validation and test data.

### 2. Leakage-aware validation

The training engines are split by engine identity:

- **80 engines** for training.
- **20 engines** for validation.

All windows belonging to an engine stay within the same split. This prevents windows from the same engine trajectory appearing in both training and validation. The scaler is also fitted only on the training engines.

### 3. LSTM model

The selected network consists of:

1. A two-layer LSTM that learns temporal dependencies across sensor sequences.
2. A small fully connected regression head that maps the learned representation to an RUL estimate.

The best recorded configuration uses a hidden size of 64 and dropout of 0.2.

### 4. Training

The training pipeline uses:

- **Optimizer:** Adam
- **Loss function:** Mean Squared Error (MSE)
- **Gradient clipping:** applied during training
- **Early stopping:** to limit unnecessary training
- **Hyperparameter selection:** three configurations compared using validation RMSE

The reported experiment was run on CPU, with one random seed and a maximum of 30 epochs.

### 5. Test evaluation

The model produces one prediction for each of the 100 unseen test engines, using the engine's final available sequence window. Performance is evaluated using RMSE in cycles.

## Evaluation metric

Root Mean Squared Error (RMSE) measures the typical scale of prediction error while penalizing larger errors more strongly:

\[
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
\]

where:

- \(N\) is the number of evaluated samples.
- \(y_i\) is the true RUL.
- \(\hat{y}_i\) is the predicted RUL.

A lower RMSE indicates more accurate RUL predictions.

## Getting started

### Requirements

Python and the dependencies listed in `requirements.txt` are required.

### Installation

Clone the repository and install its dependencies:

```bash
git clone https://github.com/ryank769/rul_lstm_fd001.git
cd rul_lstm_fd001
pip install -r requirements.txt
```

### Run training

```bash
python train.py
```

The training script uses the GPU automatically when one is available; otherwise, it can run on CPU.

### Google Colab

1. Open a Colab notebook and select **Runtime → Change runtime type → GPU** if GPU execution is desired.
2. Upload the dataset archive.
3. Extract the archive in the location expected by the training script.
4. Clone or upload this repository and install the dependencies.
5. Run `python train.py`.

### Resuming an interrupted run

Training supports resuming from saved checkpoints. If you change the code or experiment settings, remove the old `ckpt_*.pt` and `resume_*.pt` files before starting a fresh run so that an incompatible checkpoint is not reused.

## Reproducibility notes

- The results above represent a single-seed experiment, not a multi-seed average.
- The validation split is performed by engine, not by randomly splitting overlapping windows.
- The scaler is fitted on training engines only.
- The test score is reported both with capped RUL targets and with raw, uncapped RUL targets. These are distinct evaluation definitions.

## Future improvements

Potential extensions include multi-seed evaluation, comparison with additional sequence models, systematic hyperparameter optimization, and analysis of prediction errors across individual test engines.

## Acknowledgements

Dataset: NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS), FD001 turbofan engine degradation benchmark.

---

**Repository:** [ryank769/rul_lstm_fd001](https://github.com/ryank769/rul_lstm_fd001)
