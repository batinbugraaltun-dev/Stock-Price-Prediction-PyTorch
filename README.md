# Stock-Price-Prediction-PyTorch
LSTM and GRU models for stock price prediction using PyTorch
# 📈 Stock Price Prediction with PyTorch: LSTM vs. GRU

An end-to-end deep learning project comparing **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** neural network architectures for predicting Amazon (**AMZN**) stock closing prices using time-series analysis.

---

## 📌 Executive Summary

Predicting stock market prices is a challenging task due to high volatility and sequential time dependencies. In this project, we built a regression-based time-series pipeline in PyTorch. The goal is to evaluate whether a traditional LSTM or a lightweight GRU performs better in capturing temporal trends over a 10-year historical dataset.

### 🔑 Key Findings
* **Better Accuracy:** The **GRU** model outperformed the LSTM model, yielding a lower Root Mean Squared Error (**RMSE**) on unseen test data.
* **Trend Capture:** Both models successfully captured general market trends (peaks and troughs) rather than overfitting to noise.

---

## 🛠️ Project Pipeline & Methodology

1. **Data Acquisition:** 10 years of daily historical data fetched via `yfinance` (Amazon - AMZN).
2. **Preprocessing & Normalization:**
   * Scaled closing prices to range `[-1, 1]` using `MinMaxScaler`.
   * Formatted dataset using a **Sliding Window Method** with `lookback = 20` (using past 20 days to predict day 21).
3. **Train / Test Split:** 80% Training set (~1,994 samples) and 20% Test set (~498 samples) converted to PyTorch `Tensor` objects.
4. **Model Architecture:**
   * **LSTM:** 2-layer LSTM with 32 hidden units, followed by a Fully Connected (Linear) layer.
   * **GRU:** 2-layer GRU with 32 hidden units, followed by a Fully Connected (Linear) layer.
5. **Optimization:** Trained for **100 Epochs** using **MSE Loss** and **Adam Optimizer** (`learning_rate = 0.01`).

---

## 📊 Results & Performance Evaluation

After training both models for 100 epochs, models were evaluated on the test set. All normalized predictions were transformed back to original USD values (`inverse_transform`).

### 📐 Metric Comparison Table

| Metric | LSTM Model | GRU Model | Winner |
| :--- | :---: | :---: | :---: |
| **Training Epochs** | 100 | 100 | - |
| **Test MSE** | ~84.27 | ~66.80 | **GRU** |
| **Test RMSE (Avg. Dollar Error)** | **$9.18** | **$8.17** | **GRU (+$1.01 lower error)** |

> 💡 **Takeaway:** The GRU model achieved an average error margin of **$8.17**, outperforming LSTM's **$9.18** average error on Amazon stock prediction.

---

## 💻 How to Run the Project Locally

### Prerequisites
* Python 3.10+
* Anaconda / Jupyter Notebook

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR-USERNAME/Stock-Price-Prediction-PyTorch.git](https://github.com/YOUR-USERNAME/Stock-Price-Prediction-PyTorch.git)
   cd Stock-Price-Prediction-PyTorch
   pip install torch torchvision pandas numpy scikit-learn matplotlib yfinance
   jupyter notebook
   ├── Stock_Prediction.ipynb   # Main Jupyter Notebook containing full pipeline & code
├── Presentation_Slides.pdf  # Project presentation deck for final evaluation
├── README.md                # Project documentation & summary
