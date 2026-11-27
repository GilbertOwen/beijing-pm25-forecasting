# Forecasting Hourly PM2.5 Air Pollution with SimpleRNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GilbertOwen/deep-learning-gslc/blob/main/RNN_LSTM_PM25_Forecasting.ipynb)

For this Deep Learning GSLC, we use the last 24 hours of PM2.5 and weather readings to predict the next 12 hours in Beijing. We train a SimpleRNN and an LSTM in TensorFlow/Keras and compare them with persistence and Ridge regression.

| | |
|---|---|
| **Name / NIM** | Gilbert Owen / 2802432220 |
| **Notebook** | [`RNN_LSTM_PM25_Forecasting.ipynb`](RNN_LSTM_PM25_Forecasting.ipynb) (runs in Google Colab on CPU in a few minutes) |
| **Framework** | TensorFlow / Keras |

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

A recurrent neural network (RNN) reads one time step at a time. It updates its hidden state as it reads, so each step can use information from earlier steps. The formula below shows the update for a SimpleRNN.

```
h_t = tanh(W_x · x_t + W_h · h_{t-1} + b)
```

During training, the gradient goes back through these updates. It can get very small or very large, which makes it harder to learn from steps farther back.

An LSTM (Hochreiter & Schmidhuber, 1997) adds a cell state. Three gates control what that state keeps, adds, and passes to the hidden state.

| Gate | Role |
|---|---|
| Forget gate `f_t` | what to erase from the cell state |
| Input gate `i_t` | what new information to write |
| Output gate `o_t` | what part of the cell state to expose as `h_t` |

The LSTM adds new information to the part of the old cell state it keeps. This gives the gradient a more direct path across time steps. The recurrent layer also has four times as many parameters as a SimpleRNN layer of the same size.

We want to see if either model improves on the baselines and how much difference the LSTM makes.

---

## 2. Case Description

A PM2.5 forecast a few hours ahead gives people time to change outdoor plans. For example, a school could move activities indoors if it expects a pollution spike.

The order of the readings matters. A few hours of rising PM2.5 followed by a wind change tells us something different from the same readings in reverse order. We give each model a 24-hour window and predict all 12 hours ahead in one pass.

| Item | Value |
|---|---|
| Input | sliding window of the last **24 hours × 16 features** |
| Output | PM2.5 at **t+1, t+2, …, t+12** hours (12 values, µg/m³) |
| Models | SimpleRNN (64 units) and LSTM (64 units), same head and training setup |
| Baselines | **Persistence** (PM2.5 stays at its last value) and **Ridge regression** on the flattened window |
| Metrics | MAE and RMSE in µg/m³, R², MAE per forecast hour, MAE on high-pollution hours (> 150 µg/m³) |
| Split | chronological: **train 2010–2012**, **validation 2013**, **test 2014** |

We split the data by year. With a random split, nearby hours from the same pollution episode could end up in both training and test windows.

---

## 3. Data Description

We use the Beijing PM2.5 dataset from UCI. It combines hourly PM2.5 readings from the US Embassy in Beijing with weather readings from Beijing Capital International Airport. The CSV has 43,824 rows and 13 columns and covers every hour from 2010 to 2014.

The repo includes a copy at [data/pollution.csv](data/pollution.csv). The notebook downloads a copy if the local file is missing. UCI lists Liang et al. (2015) as the introductory paper and provides the dataset under CC BY 4.0. [UCI dataset](https://archive.ics.uci.edu/dataset/381/beijing%2Bpm2%2B5%2Bdata)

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

From the histogram, we can see that PM2.5 is right-skewed. The median is 72 µg/m³ and the maximum is 994 µg/m³. Large errors on those peaks can raise RMSE.

In the hourly plot, average PM2.5 is highest around midnight and lowest in the afternoon. The monthly plot shows higher averages from October to February. We also got an average of about 70 µg/m³ with north-west wind and 126 µg/m³ when the wind was calm or variable.

Autocorrelation drops from 0.97 at 1 hour to 0.75 at 6 hours, 0.56 at 12 hours and 0.40 at 24 hours. This helps explain why the last reading gives a good forecast for the next hour.

### Preprocessing

| Step | Detail |
|---|---|
| Missing values | Linear interpolation fills up to six consecutive missing readings inside a PM2.5 gap. We skip any window that still has missing values in the input or target. |
| Encoding | one-hot wind direction; hour and month as sin/cos so the cycle wraps around |
| Extra feature | `log1p(PM2.5)` alongside raw PM2.5 to soften the skew |
| Scaling | z-score, with statistics computed on **2010–2012 only** to avoid leakage |
| Windowing | 24-hour input → 12-hour target. Samples: **23,544 train / 8,634 val / 8,530 test** |
| Target | We train the networks to predict the change from the last PM2.5 value in each input window and add that value back after prediction. On the 2013 validation set, LSTM t+1 MAE went from about 19.7 to 13.3 µg/m³ with this setup. |

---

## 4. Performance Analysis

We evaluate on the 2014 test set. For the overall scores and error by horizon, we score each of the three runs separately and average the results. Where a table shows ±, it gives the standard deviation across seeds.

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

For this plot and the error breakdown below, we average the three forecasts for each neural network before calculating errors.

### Error by pollution level (t+6, MAE in µg/m³)

| Actual PM2.5 | Share of hours | Persistence | Ridge | SimpleRNN | LSTM |
|---|---|---|---|---|---|
| 0–35 | 29% | **27.0** | 31.9 | 29.2 | 29.6 |
| 35–75 | 23% | 31.9 | 29.4 | 27.2 | **26.8** |
| 75–150 | 28% | 38.0 | 26.6 | **26.5** | 26.8 |
| 150–250 | 12% | 56.2 | 44.2 | 43.3 | **43.1** |
| > 250 | 8% | **77.1** | 97.3 | 88.8 | 81.5 |

### Interpretation

From the overall results, the LSTM has the lowest MAE at 33.19 µg/m³. That is about 11% lower than persistence and 5% lower than Ridge. The gap between LSTM and SimpleRNN is 0.64 µg/m³, about 1.5 times either model's standard deviation across seeds. Their RMSE is nearly the same.

At t+1, the four methods are between 11.82 and 11.95 µg/m³. SimpleRNN is 0.06 µg/m³ below persistence. By t+12, the LSTM reaches 46.30 µg/m³ and persistence reaches 53.43 µg/m³. That is a 13.3% drop in MAE.

Looking at the learning curves, the LSTM reaches its lowest validation loss in the first 1–3 epochs. Training loss keeps going down after that.

In the February example, both networks react late to sharp rises. At t+6, the LSTM forecast averaged across seeds has a mean error of −45.8 µg/m³ on hours above 150 µg/m³. On hours above 250 µg/m³, persistence has the lowest MAE of the four methods, at 77.1 µg/m³.

### Limitations and possible improvements

- The data comes from one PM2.5 station in Beijing from 2010 to 2014.
- Interpolation runs before the split and can use a later reading to fill a missing input. Some targets are also interpolated. The saved results cover this retrospective setup.
- We only use past weather as model features. We could try adding weather forecasts, a longer look-back, a smaller LSTM, a GRU, or a loss that gives more weight to pollution peaks. We could also try predicting AQI categories for alerts.
- We chose the settings with a small manual search on the 2013 validation set.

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

In Google Colab, click the badge at the top and select **Runtime → Run all**. Choose a CPU runtime. The notebook downloads the dataset if it needs a copy.

To run it locally, open a terminal in the repo folder.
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

We keep a window if its input and target are in the same split and all values are available after interpolation. This excerpt shows the window loop.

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
        X.append(xw)
        y.append(yw)
    return np.array(X), np.array(y)
```

We switch between SimpleRNN and LSTM and keep the rest of the model the same.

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

We train on the change from the last PM2.5 value in each window. Early stopping uses the 2013 validation set.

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
Python 3.13, TensorFlow 2.21 (CPU), pandas 3.0, scikit-learn, matplotlib. A new run in Colab can give slightly different scores.

---

## References
* Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
* Liang, X., Zou, T., Guo, B., Li, S., Zhang, H., Zhang, S., Huang, H., & Chen, S. X. (2015). Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating. *Proceedings of the Royal Society A*, 471(2182), 20150257. [Paper DOI](https://doi.org/10.1098/rspa.2015.0257)
* Chen, S. (2015). Beijing PM2.5 [Dataset]. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5JS49)
