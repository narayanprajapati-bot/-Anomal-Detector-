# Anomaly Detector with Hidden Markov Models

A real-time anomaly detection system for machine sensor data. A Gaussian-emission
Hidden Markov Model (HMM) is trained on **normal** operating data only. A sliding
window then scores a continuous test stream, and windows whose log-likelihood falls
below a learned threshold are flagged as anomalies.

## Features

- Gaussian-emission HMM trained with [`hmmlearn`](https://hmmlearn.readthedocs.io/)
- Model selection for the number of hidden states (BIC, AIC, held-out likelihood)
- Anomaly threshold taken from the likelihood distribution of normal data
- Sliding-window scoring (batch) and a `StreamingDetector` class (one sample at a time)
- Persistence rule (N consecutive low windows) to suppress isolated false alarms
- Evaluation against ground truth, plus a per-sensor z-score baseline for comparison
- Visualisations: model selection, threshold histogram, sensor stream with anomaly overlay, window scores

## Project structure

```
.
├── anomaly_detector.py                 # full pipeline (data, training, detection, plots)
├── requirements.txt                    # dependencies
├── README.md
├── HMM_Anomaly_Detector_Report.pdf     # full written report
├── HMM_Anomaly_Detector_Report.docx    # same report in Word format
└── results/                            # created when the script runs
    ├── fig1_model_selection.png
    ├── fig2_threshold.png
    ├── fig3_detection.png              # raw readings + detected anomaly regions
    ├── fig4_scores.png
    └── summary.json                    # metrics, chosen K, threshold, fitted parameters
```

## Installation

Python 3.9 or newer is recommended.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python anomaly_detector.py
```

The script prints the headline metrics and writes all figures and `summary.json`
to the `results/` folder. The random seed is fixed (`SEED = 42`), so runs are
reproducible for a given library version.

### Using the streaming detector

```python
from anomaly_detector import StreamingDetector

detector = StreamingDetector(model, scaler, threshold, window=30, min_consecutive=3)
for sample in sensor_stream:              # sample: array of 3 raw sensor values
    score, alarm = detector.update(sample)
    if alarm:
        print("Anomaly detected, window score:", score)
```

`model`, `scaler` and `threshold` are the trained `GaussianHMM`, the fitted
`StandardScaler` and the calibrated threshold produced in `main()`.

## Configuration

All tunable settings live in the `Config` dataclass at the top of `anomaly_detector.py`:

| Parameter | Default | Meaning |
|---|---|---|
| `window` | 30 | Sliding-window length in time steps |
| `stride` | 1 | Step between windows |
| `percentile` | 0.5 | Threshold = this percentile of normal window scores |
| `min_consecutive` | 3 | Consecutive low windows required to raise an alarm |
| `candidate_states` | 1–6 | Hidden-state counts tried during model selection |
| `n_iter` | 100 | Maximum EM iterations |
| `train_len` / `test_len` | 12000 / 4000 | Length of simulated normal and test streams |

## Method in brief

1. **Data:** a simulator generates three sensors (vibration, temperature, motor current)
   from a machine that moves between three regimes (idle, normal load, high load).
   Five faults are injected into the test stream: vibration burst, temperature drift,
   variance burst, regime mismatch and current offset.
2. **Model selection:** HMMs with 1 to 6 states are fitted, and the number of states
   is chosen by lowest BIC, supported by held-out likelihood (3 states chosen).
3. **Threshold:** the score is the window log-likelihood divided by window length.
   The threshold is a low percentile of this score on held-out normal data.
4. **Detection:** each window of the test stream is scored. An alarm requires
   `min_consecutive` consecutive windows below the threshold.
5. **Evaluation:** point-level precision, recall and F1, event-level detection,
   and false-alarm episodes, compared with a 4-sigma z-score baseline.

## Results

In the reference run, the detector found all 5 injected faults (point-level recall about
0.92, F1 about 0.79, one false-alarm episode), whereas the z-score baseline found 2 of 5.
Exact values depend on the `hmmlearn` version, so run the script and check
`results/summary.json` for the numbers from your own environment. See the report for
the full analysis.

## Using your own data

Replace the simulation step in `main()` with your data loading code:

- `normal`: a NumPy array of shape `(n_samples, n_features)` containing normal readings only
- `test_raw`: the stream to monitor, with the same feature columns

Update `FEATURES` with your sensor names. Ground-truth labels are optional and only
needed for the evaluation step.

## Limitations

- The bundled data is simulated, so real-world performance will differ.
- Gradual drifts are detected later than abrupt faults.
- The model should be retrained periodically if normal behaviour changes over time.

## Requirements

`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `hmmlearn`
