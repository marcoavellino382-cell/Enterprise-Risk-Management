# 🛡️ Enterprise Risk Management (ERM) System

An interactive quantitative risk management dashboard built with **Python**, **SciPy**, **NumPy**, **Plotly**, and **Streamlit**. This system enables portfolio managers and risk analysts to evaluate market risk exposure using institutional-grade methodologies, including **Value at Risk (VaR)**, **Conditional Value at Risk (CVaR)**, **Correlated Monte Carlo Simulations**, **Dynamic Volatility Modeling**, and **Stress Testing**.

---

## ✨ Key Features

* **Multi-Methodology VaR & CVaR Engine:**
  * **Historical Simulation:** Non-parametric estimation based on empirical return quantiles.
  * **Parametric (Normal & Student's *t*):** Analytical risk metrics accounting for skewness and *fat tails* via Maximum Likelihood Estimation (`scipy.stats.t.fit`).
  * **Monte Carlo VaR/CVaR:** Forward-looking tail risk derived from thousands of simulated terminal portfolio values.
* **Correlated Monte Carlo Simulation:**
  * Simulates multi-asset price paths using **Geometric Brownian Motion (GBM)**.
  * Preserves empirical cross-asset correlations by applying **Cholesky Decomposition** (\(L L^T = \Sigma\)) to standard normal random shocks.
* **Dynamic Volatility Analysis:**
  * Compares standard 30-day **Rolling Volatility** against J.P. Morgan's **RiskMetrics EWMA** model (λ = 0.94) to capture volatility clustering.
* **Historical & Hypothetical Stress Testing:**
  * **Historical Scenarios:** Evaluates current portfolio resilience against major market downturns (*2008 Subprime Crisis*, *2020 COVID-19 Crash*, *2022 Inflation & Rate Shock*).
  * **Hypothetical Shock Simulator:** Interactive sliders to test custom instantaneous asset shocks.
* **Interactive Risk Dashboard:**
  * Dark-themed, institutional UI built with **Streamlit** and **Plotly** featuring fan charts, P&L distributions, and correlation heatmaps.

---

## 🏗️ Project Architecture

```text
enterprise-risk-management/
├── app.py                   # Streamlit dashboard & Plotly visualizations
├── requirements.txt         # Project dependencies
├── .gitignore               # Git ignore rules
├── README.md                # Project documentation
└── erm_system/              # Core quantitative engine
    ├── __init__.py
    ├── portfolio.py         # Data ingestion (yfinance), log returns & covariance matrix
    ├── risk_metrics.py      # Historical, Parametric (Normal/t-Student) & MC VaR/CVaR
    ├── monte_carlo.py       # Multivariate GBM simulator with Cholesky decomposition
    ├── volatility.py        # Rolling & EWMA volatility models
    └── stress_test.py       # Historical crisis replay & custom shock scenarios
```

---

## 📐 Mathematical Methodology

### 1. Value at Risk (VaR) & Expected Shortfall (CVaR)
Given a confidence level $\alpha \in (0,1)$ and a loss distribution $L$:
* **VaR** represents the maximum expected loss over a target horizon $T$:
  $$\text{VaR}_\alpha = \inf \{ l \in \mathbb{R} : P(L > l) \le 1 - \alpha \}$$
* **CVaR (Expected Shortfall)** measures the expected loss conditional on exceeding the VaR threshold:
  $$\text{CVaR}_\alpha = \mathbb{E}[L \mid L \ge \text{VaR}_\alpha]$$

### 2. Multivariate Monte Carlo with Cholesky Decomposition
To model correlated asset returns, the covariance matrix $\Sigma$ is decomposed into a lower triangular matrix $L$ such that $\Sigma = L L^T$. At each time step $\Delta t$:
$$S_{i, t+\Delta t} = S_{i, t} \exp\left( \left(\mu_i - \frac{1}{2}\sigma_i^2\right)\Delta t + (L \mathbf{Z})_i \sqrt{\Delta t} \right)$$
where $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$.

### 3. EWMA Volatility (RiskMetrics)
Exponentially Weighted Moving Average variance updates recursively with decay factor $\lambda = 0.94$:
$$\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) r_{t-1}^2$$



## ⚠️ Disclaimer
*This software is developed for educational and portfolio demonstration purposes only. It does not constitute financial or investment advice.*
