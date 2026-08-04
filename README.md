# 📈 Time-Series Stock Price Prediction with PyTorch: LSTM vs. GRU

An end-to-end Deep Learning and Time-Series Forecasting project that implements, trains, and evaluates **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** architectures using **PyTorch** to predict historical stock closing prices (Amazon - AMZN).

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Theoretical Background](#-theoretical-background)
4. [Dataset & Data Preprocessing](#-dataset--data-preprocessing)
5. [Model Architectures](#-model-architectures)
6. [Training Strategy & Loss Optimization](#-training-strategy--loss-optimization)
7. [Experimental Results & Evaluation](#-experimental-results--evaluation)
8. [Installation & Local Execution](#-installation--local-execution)
9. [Repository Structure](#-repository-structure)
10. [Future Scope](#-future-scope)

---

## 📌 Project Overview

Financial stock markets are highly volatile, dynamic, and complex non-linear time-series environments. Traditional statistical models (like ARIMA or SARIMA) often struggle to capture long-term sequence dependencies and sudden non-linear market shifts.

This project implements two prominent Recurrent Neural Network (RNN) variants—**LSTM** and **GRU**—built from scratch using **PyTorch (`nn.Module`)**. The core goal is to perform a rigorous comparison between the traditional gating mechanism of LSTMs and the streamlined structure of GRUs on 10 years of daily Amazon (AMZN) stock data.

---

## 🎯 Problem Statement

Given a historical sequence of closing stock prices over a sliding window of $N$ previous business days:
$$\mathbf{X}_{t} = [x_{t-N+1}, x_{t-N+2}, \dots, x_{t}]$$

Predict the exact continuous closing price for the next immediate business day ($t+1$):
$$\hat{y}_{t+1} = f(\mathbf{X}_{t})$$

Where $N = 20$ (lookback period) and the model target is a single continuous scalar value ($y_{t+1}$).

---

## 🧠 Theoretical Background

### 1. Long Short-Term Memory (LSTM)
LSTMs mitigate the vanishing/exploding gradient problem in standard RNNs by maintaining a persistent **Cell State ($C_t$)** alongside a **Hidden State ($h_t$)**. It utilizes 3 internal gates:
* **Forget Gate ($f_t$):** Controls what information to discard from cell state.
* **Input Gate ($i_t$):** Regulates new incoming information to store in cell state.
* **Output Gate ($o_t$):** Determines the next hidden state based on the cell state.

### 2. Gated Recurrent Unit (GRU)
GRUs are a lighter, more modern variant of LSTMs. They merge the cell state and hidden state into a single **Hidden State ($h_t$)** and reduce internal gating to only 2 gates:
* **Reset Gate ($r_t$):** Determines how to combine new input with previous memory.
* **Update Gate ($z_t$):** Controls how much of the previous memory to keep.

> **Theoretical Hypothesis:** Because GRUs have fewer parameters and no separate cell state, they often train faster and exhibit superior generalization on smaller sequence datasets compared to LSTMs.

---

## 🛠️ Dataset & Data Preprocessing

* **Data Source:** Live financial market data fetched via the `yfinance` API (Ticker: `AMZN`).
* **Timeframe:** 10 Years of historical daily trading data.
* **Feature Selection:** Daily `Close` (Closing Price) column.

### Data Preparation Steps:
1. **Feature Scaling (Normalization):** 
   Neural networks perform optimally when numerical ranges are bounded. Prices are scaled to the range $[-1, 1]$ using `MinMaxScaler`:
   $$x' = \frac{x - x_{min}}{x_{max} - x_{min}} \cdot (max - min) + min$$

2. **Sliding Window Transformation:**
   Transformed 1D price array into 3D sequential feature tensors. A rolling sequence length of **20 days** (`lookback = 20`) is used to predict day 21.

3. **Train / Test Division:**
   * **Training Set:** First 80% of historical sequences (~1,994 sequence samples).
   * **Test Set:** Final 20% unseen historical sequences (~498 sequence samples).
   * *Sequential order is preserved to prevent data leakage (look-ahead bias).*

4. **PyTorch Tensor Formatting:**
   All NumPy arrays converted to float32 PyTorch tensors formatted as `(Batch_Size, Sequence_Length, Feature_Dim)` $\rightarrow$ `(N, 20, 1)`.

---

## 🏗️ Model Architectures

Both models were constructed using PyTorch's Object-Oriented `nn.Module` class with matching layer capacities to ensure a fair comparison.

| Hyperparameter | LSTM Architecture | GRU Architecture |
| :--- | :--- | :--- |
| **Input Dimension (`input_dim`)** | 1 (Close Price) | 1 (Close Price) |
| **Hidden Layer Dimension (`hidden_dim`)** | 32 | 32 |
| **Number of Recurrent Layers (`num_layers`)** | 2 | 2 |
| **Batch First** | `True` | `True` |
| **Internal Memory States** | Hidden State ($h_0$) + Cell State ($c_0$) | Hidden State ($h_0$) only |
| **Output Layer (`self.fc`)** | Linear Layer ($32 \rightarrow 1$) | Linear Layer ($32 \rightarrow 1$) |

---

## ⚙️ Training Strategy & Loss Optimization

Both neural networks were trained independently under identical conditions:

* **Epochs:** 100 iterations over the training set.
* **Loss Function:** Mean Squared Error Loss (`nn.MSELoss`)
  $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
* **Optimizer:** Adam Optimizer (`torch.optim.Adam`) with a Learning Rate ($\alpha = 0.01$).
* **Execution Environment:** Local Python Anaconda environment via Jupyter Notebook.

---

## 📊 Experimental Results & Evaluation

After 100 training epochs, both models generated predictions on the unseen 20% test dataset. All output values were converted back from normalized $[-1, 1]$ bounds to original **US Dollar ($)** figures using `scaler.inverse_transform`.

### 1. Quantitative Performance Metrics

| Metric | LSTM Model | GRU Model | Best Performer |
| :--- | :---: | :---: | :---: |
| **Training Epochs** | 100 | 100 | - |
| **Final Training Loss (MSE)** | 0.0011 | **0.0005** | **GRU** |
| **Test Set MSE** | ~84.27 | **~66.80** | **GRU** |
| **Test Set RMSE (Dollar Error)** | **$9.18** | **$8.17** | **GRU (+$1.01 lower error)** |

### 2. Performance Summary
* **Prediction Accuracy:** The **GRU model outperformed the LSTM model**, achieving an average dollar error margin of **$8.17** per prediction compared to **$9.18** for LSTM.
* **Convergence & Stability:** The GRU reached a lower MSE loss faster during training, demonstrating higher parameter efficiency.
* **Trend Alignment:** Visual evaluation confirms both models effectively learned non-linear market trends, accurately predicting major market dips and upward surges without severe lag or overfitting.

---

## 💻 Installation & Local Execution

To run this notebook and reproduce the experiments locally on your machine:

### Prerequisites
* Anaconda Distribution or Python 3.10+ installed.

### Step-by-step Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/batinbugraaltun-dev/Stock-Price-Prediction-PyTorch
   cd Stock-Price-Prediction-PyTorch
   
 # Presentation

The presentation video exceeds GitHub's file size limit and is available here:

https://youtu.be/QVTKu7234dY?si=_KUYv7flmAGCIsBd
