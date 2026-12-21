# Predictive Maintenance using LSTM on NASA C-MAPSS FD001

Predicts aircraft engine Remaining Useful Life (RUL) from multivariate sensor time series.

## Run
    pip install -r requirements.txt
    python train.py        # uses the GPU automatically if available

On Google Colab: Runtime > Change runtime type > GPU, upload the zip, unzip, then run the same command.
Interrupted runs resume. Delete `ckpt_*.pt` and `resume_*.pt` after changing the code or settings.

## Method
- Data: 100 training and 100 test engines, one operating condition, one fault mode. Constant sensors are dropped.
- Target: piecewise-linear RUL, capped at 125 cycles.
- Split: by engine (80 train, 20 validation) so no engine appears in both. The scaler is fit on training engines only.
- Model: 2-layer LSTM, then a small dense head. Adam, MSE loss, gradient clipping, early stopping.
- Tuning: three configurations (window, hidden size, dropout), chosen by validation RMSE.
- Test: one prediction per unseen test engine, from its last window.

## Results (CPU run, single seed, max 30 epochs)
| Metric | RMSE (cycles) |
|---|---|
| Validation (all windows, 20 engines) | 11.48 |
| Test, true RUL capped at 125 | 14.08 |
| Test, raw true RUL | 15.60 |

Best configuration: window 50, hidden 64, 2 layers, dropout 0.2. See `results.png`.
