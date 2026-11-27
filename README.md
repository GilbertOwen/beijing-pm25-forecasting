# Forecasting Hourly PM2.5 Air Pollution with SimpleRNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GilbertOwen/deep-learning-gslc/blob/main/RNN_LSTM_PM25_Forecasting.ipynb)

Deep Learning GSLC: RNN and LSTM practice.
This project uses the last 24 hours of air-quality and weather data to forecast PM2.5 pollution for each of the next 12 hours. It compares a **SimpleRNN** and an **LSTM** against two simple baselines.

| | |
|---|---|
| **Name / NIM** | _fill in_ |
| **Notebook** | [`RNN_LSTM_PM25_Forecasting.ipynb`](RNN_LSTM_PM25_Forecasting.ipynb) (runs in Google Colab on CPU in a few minutes) |
| **Framework** | TensorFlow / Keras |

**Result in one line:** the LSTM reached a test MAE of **33.2 µg/m³**. That is 11% better than the naive "no change" forecast and 5% better than linear regression, with most of the gain at 6–12 hours ahead. It was only marginally better than the SimpleRNN (33.8 µg/m³).

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

A **Recurrent Neural Network (RNN)** reads a sequence one step at a time and keeps a hidden state that summarises everything it has seen so far:

```
h_t = tanh(W_x · x_t + W_h · h_{t-1} + b)
```

This makes RNNs a natural fit for time series, where the order of observations matters. The weakness of the plain (Simple) RNN is training: the gradient is multiplied by `W_h` at every step back in time, so it tends to vanish or explode. In practice the network struggles to learn dependencies that span many steps.

The **Long Short-Term Memory (LSTM)** network (Hochreiter & Schmidhuber, 1997) adds a separate **cell state** `c_t` controlled by three gates:

| Gate | Role |
|---|---|
| Forget gate `f_t` | what to erase from the cell state |
| Input gate `i_t` | what new information to write |
| Output gate `o_t` | what part of the cell state to expose as `h_t` |

Because the cell state is updated mostly *additively* (`c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t`), gradients can flow across many time steps. The cost is about four times the parameters of a SimpleRNN with the same number of units.

**Goal of this project:** apply both architectures to a real forecasting problem under identical conditions and answer two questions honestly:
1. Do they beat simple, non-deep-learning baselines?
2. Is the LSTM actually better than the SimpleRNN on this task?

---

## 2. Case Description

**Problem.** Fine particulate matter (PM2.5, particles < 2.5 µm) penetrates deep into the lungs and is linked to respiratory and cardiovascular disease. Large Asian cities, including Jakarta, regularly reach "unhealthy" PM2.5 levels. An hours-ahead forecast lets people and authorities act *before* an episode: moving school activities indoors, warning sensitive groups, or scheduling traffic restrictions.

**Why a recurrent model?** PM2.5 depends on the *recent sequence* of conditions, not just the current snapshot. Pollution builds up over hours of calm, humid air and is cleared by a shift to a strong north-west wind. The same set of readings in a different order implies a different future.

**Formulation:** many-to-one sequence regression with a multi-step output.

| Item | Value |
|---|---|
| Input | sliding window of the last **24 hours × 16 features** |
| Output | PM2.5 at **t+1, t+2, …, t+12** hours (12 values, µg/m³) |
| Models | SimpleRNN (64 units) and LSTM (64 units), same head and training setup |
| Baselines | **Persistence** (PM2.5 stays at its last value) and **Ridge regression** on the flattened window |
| Metrics | MAE and RMSE in µg/m³, R², MAE per forecast hour, MAE on high-pollution hours (> 150 µg/m³) |
| Split | chronological: **train 2010–2012**, **validation 2013**, **test 2014** |

The chronological split matters. A random split would put hours from the same pollution episode in both train and test, which inflates scores. Here the model is tested on a year it has never seen.

---

## 3. Data Description

**Dataset:** *Beijing PM2.5 Data*, UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data); Liang et al., 2015). It contains hourly PM2.5 measured at the US Embassy in Beijing, joined with weather observations from Beijing Capital International Airport.

* **Size:** 43,824 rows (every hour from 2010-01-01 00:00 to 2014-12-31 23:00), 13 columns
* **File:** a copy is included at [`data/pollution.csv`](data/pollution.csv) for reproducibility. The notebook re-downloads it if missing. See the UCI page for license terms.

| Column | Description | Unit / type |
|---|---|---|
| `No` | row index | int |
| `year`, `month`, `day`, `hour` | timestamp | int |
| **`pm2.5`** | PM2.5 concentration (**target**) | µg/m³ |
| `DEWP` | dew point | °C |
| `TEMP` | temperature | °C |
| `PRES` | air pressure | hPa |
| `cbwd` | combined wind direction: `NE`, `NW`, `SE`, `cv` (calm/variable) | category |
| `Iws` | cumulated wind speed | m/s |
| `Is` | cumulated hours of snow | h |
| `Ir` | cumulated hours of rain | h |

### Data quality and statistics

| Statistic | PM2.5 |
|---|---|
| Missing | 2,067 hours (4.72%) in 214 gaps: median gap 1 h, 74% of gaps ≤ 6 h, longest 155 h |
| Mean / median | 98.6 / 72.0 µg/m³ |
| Std | 92.1 µg/m³ |
| Min / max | 0 / 994 µg/m³ |

No other column has missing values.

![EDA overview](figures/eda_overview.png)

**What the exploration shows:**
* **Strong short-term memory:** autocorrelation of PM2.5 is 0.97 at a 1-hour lag, 0.75 at 6 h, 0.56 at 12 h and 0.40 at 24 h. The last value is a very strong 1-hour forecast, and its usefulness decays over the 12-hour horizon.
* **Heavy right skew:** most hours are below 150 µg/m³, but rare episodes reach close to 1,000 µg/m³, and these dominate RMSE.
* **Daily and seasonal cycles:** levels peak around midnight and bottom out in mid-afternoon, and are higher from October to February.
* **Wind matters:** mean PM2.5 is 70 µg/m³ under north-west wind but 126 µg/m³ when the wind is calm or variable.

### Preprocessing

| Step | Detail |
|---|---|
| Missing values | linear interpolation of PM2.5 gaps ≤ 6 h; windows touching longer gaps are **dropped**, because filling multi-day gaps would invent targets |
| Encoding | one-hot wind direction; hour and month as sin/cos so the cycle wraps around |
| Extra feature | `log1p(PM2.5)` alongside raw PM2.5 to soften the skew |
| Scaling | z-score, with statistics computed on **2010–2012 only** to avoid leakage |
| Windowing | 24-hour input → 12-hour target. Samples: **23,544 train / 8,634 val / 8,530 test** |
| Target | the networks predict the **change** from the last observed PM2.5; the last value is added back afterwards. This was chosen on the validation year (LSTM t+1 MAE 19.7 → 13.3 µg/m³) |

---

## 4. Performance Analysis

All numbers are on the held-out **2014 test year**. The neural networks were each trained with **3 random seeds**, and results are reported as mean ± standard deviation.

### Overall results

| Model | Params | MAE ↓ | RMSE ↓ | R² ↑ | MAE on hours > 150 µg/m³ | Train time (CPU) |
|---|---|---|---|---|---|---|
| Persistence | 0 | 37.48 | 61.93 | 0.56 | 61.8 | – |
| Ridge regression | 4.6k | 34.98 | 53.92 | 0.67 | 63.0 | < 1 s |
| SimpleRNN | 6.0k | 33.83 ± 0.41 | 52.64 ± 0.28 | 0.68 | 59.6 ± 2.2 | ~16 s |
| **LSTM** | 21.5k | **33.19 ± 0.43** | **52.63 ± 0.79** | 0.68 | **58.1 ± 2.3** | ~26 s |

Raw numbers: [`results/test_metrics.csv`](results/test_metrics.csv)

### Error by forecast horizon

![MAE by horizon](figures/mae_by_horizon.png)

| Horizon | Persistence | Ridge | SimpleRNN | LSTM | LSTM gain vs persistence |
|---|---|---|---|---|---|
| t+1 | 11.88 | 11.95 | **11.82** | 11.89 | −0.1% |
| t+3 | 25.26 | 24.98 | 24.08 | **23.68** | 6.2% |
| t+6 | 38.65 | 36.31 | 34.95 | **34.09** | 11.8% |
| t+12 | 53.43 | 48.32 | 47.35 | **46.30** | 13.3% |

Full table: [`results/mae_per_horizon.csv`](results/mae_per_horizon.csv)

### Learning curves

![Learning curves](figures/learning_curves.png)

### Example forecast: February 2014 pollution episode (6 hours ahead)

![Forecast example](figures/forecast_example.png)

### Error by pollution level (t+6, MAE in µg/m³)

| Actual PM2.5 | Share of hours | Persistence | Ridge | SimpleRNN | LSTM |
|---|---|---|---|---|---|
| 0–35 | 29% | **27.0** | 31.9 | 29.2 | 29.6 |
| 35–75 | 23% | 31.9 | 29.4 | 27.2 | **26.8** |
| 75–150 | 28% | 38.0 | 26.6 | **26.5** | 26.8 |
| 150–250 | 12% | 56.2 | 44.2 | 43.3 | **43.1** |
| > 250 | 8% | **77.1** | 97.3 | 88.8 | 81.5 |

### Interpretation

1. **The recurrent models do help, but modestly.** The LSTM lowers average MAE by 11% compared with persistence and by 5% compared with Ridge regression, which sees exactly the same inputs. Part of the benefit therefore comes from the extra weather information (which Ridge also exploits), and part from the non-linear sequence modelling.
2. **Gains grow with the horizon.** At t+1 nobody beats persistence: with a lag-1 autocorrelation of 0.97, "no change" is near-optimal. At 6–12 hours ahead, recent wind, humidity and pressure carry information that the current PM2.5 value alone does not, and the LSTM is 12–14% better than persistence.
3. **LSTM vs SimpleRNN: slightly better, not decisively.** The MAE difference (0.64 µg/m³) is about 1.5 seed standard deviations, and RMSE is the same. The LSTM's advantage is clearest at t+12 (46.3 vs 47.4) and on extreme hours (81.5 vs 88.8 above 250 µg/m³). With a 24-step input, the SimpleRNN's vanishing-gradient problem has little room to show; a longer look-back would be a fairer test of the LSTM's memory.
4. **The LSTM overfits fast.** In the learning curves, validation loss is lowest within the first 1–3 epochs and then rises while training loss keeps falling. With 3.6× the parameters of the SimpleRNN and a year-to-year distribution shift (2010–2012 → 2013), extra capacity is partly wasted. Early stopping with best-weight restore is what keeps the result competitive.
5. **Main weakness: peaks.** Both networks under-predict severe pollution (LSTM mean bias of −46 µg/m³ on hours above 150 µg/m³) and react to sharp rises several hours late, as the February plot shows. On hours above 250 µg/m³, plain persistence is the most accurate method. Errors are pulled toward the average because MSE training is dominated by the many ordinary hours. For a health-alert system this is the most important limitation.

### Limitations and possible improvements
* One station and one city in 2010–2014; results do not automatically transfer to Jakarta or to later years.
* The models only see the past. Adding numerical **weather forecasts** for the next 12 hours would likely improve the onset of episodes more than any architecture change.
* Worth trying: a longer look-back (72–168 h), recurrent dropout or fewer units against overfitting, a GRU or stacked LSTM, a loss that up-weights high-pollution hours, and an AQI-category classifier for alerts.
* Hyperparameters were chosen with a small manual search on the 2013 validation year, not an exhaustive search.

---

## 5. Coding

### Repository structure

```
.
├── RNN_LSTM_PM25_Forecasting.ipynb   # full pipeline, executed with outputs
├── data/pollution.csv                # Beijing PM2.5 dataset (UCI)
├── figures/                          # plots generated by the notebook
├── results/                          # metrics CSVs generated by the notebook
├── requirements.txt
└── README.md
```

### How to run

**Google Colab (recommended):** click the **Open in Colab** badge at the top, then *Runtime → Run all*. All libraries are pre-installed in Colab and the dataset downloads automatically. A CPU runtime is enough; the full run takes a few minutes.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook RNN_LSTM_PM25_Forecasting.ipynb
```

### Pipeline

| Notebook section | What it does |
|---|---|
| 3. Setup | imports, fixed random seeds |
| 4. Data Description | load the CSV, check missing values and gaps, EDA plots, autocorrelation |
| 5. Data Preparation | interpolation, feature engineering, chronological split, scaling, windowing |
| 6. Baselines | persistence and Ridge regression |
| 7. Models | build, train (3 seeds each) and plot learning curves for SimpleRNN and LSTM |
| 8. Performance Analysis | metrics table, per-horizon MAE, example forecast, error by pollution level, bias check |
| 9. Conclusion | findings and limitations |

### Key code

**Sliding windows.** Every sample must lie inside one split and contain no unfilled gap:

```python
LOOKBACK, HORIZON = 24, 12

def make_windows(mask):
    X, y = [], []
    for t in np.where(mask)[0]:
        lo, hi = t - LOOKBACK + 1, t + HORIZON
        if lo < 0 or hi >= len(X_all) or not (mask[lo] and mask[hi]):
            continue
        xw, yw = X_all[lo:t + 1], pm_scaled[t + 1:hi + 1]
        if np.isnan(xw).any() or np.isnan(yw).any():
            continue
        X.append(xw); y.append(yw)
    return np.array(X), np.array(y)
```

**Model.** SimpleRNN and LSTM share everything except the recurrent layer:

```python
def build_model(cell, units=64):
    Layer = {"SimpleRNN": tf.keras.layers.SimpleRNN, "LSTM": tf.keras.layers.LSTM}[cell]
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(LOOKBACK, len(FEATURES))),   # (24, 16)
        Layer(units),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(HORIZON),                     # 12 hourly forecasts
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse", metrics=["mae"])
    return model
```

**Training.** The network predicts the change from the last observation; early stopping is on the 2013 validation year:

```python
last_tr = X_tr[:, -1, 0:1]                       # last scaled PM2.5 of each window
model.fit(X_tr, y_tr - last_tr,
          validation_data=(X_va, y_va - X_va[:, -1, 0:1]),
          epochs=60, batch_size=128,
          callbacks=[tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
                     tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
pred = to_ugm3(model.predict(X_te) + X_te[:, -1, 0:1])   # back to µg/m³
```

### Environment used for the saved run
Python 3.13, TensorFlow 2.21 (CPU), pandas 3.0, scikit-learn, matplotlib. TensorFlow training is not bit-for-bit reproducible across hardware, so a Colab re-run may differ slightly in the last digits.

---

## References
* Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
* Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., & Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating. *Proceedings of the Royal Society A*, 471.
* Beijing PM2.5 Data, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
