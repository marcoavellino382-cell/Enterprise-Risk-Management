from portfolio import Portfolio
from risk_metrics import RiskMetrics
from monte_carlo import MonteCarloSimulator
from volatility import VolatilityAnalyzer
from stress_test import StressTester

# 1. Configurazione Portafoglio ($100,000)
tickers = ["SPY", "TLT", "GLD", "QQQ"]
weights = [0.40, 0.30, 0.15, 0.15]
port = Portfolio(tickers, weights, initial_value=100000)
port.fetch_data(start_date="2008-01-01", end_date="2025-12-31")

# 2. VaR & CVaR (95%, orizzonte 10 giorni)
rm = RiskMetrics(port.portfolio_returns, port.initial_value)
hist_var, hist_cvar = rm.historical_var_cvar(0.95, 10)
param_var, param_cvar = rm.parametric_var_cvar(0.95, 10, dist="t")

print(f"VaR Storico (10g, 95%): ${hist_var:,.2f} | CVaR: ${hist_cvar:,.2f}")
print(f"VaR t-Student (10g, 95%): ${param_var:,.2f} | CVaR: ${param_cvar:,.2f}")

# 3. Monte Carlo (10.000 simulazioni a 10 giorni)
mc = MonteCarloSimulator(port.returns, port.weights, port.initial_value)
paths = mc.run_simulation(days=10, num_simulations=10000)
mc_var, mc_cvar = rm.monte_carlo_var_cvar(paths[-1], 0.95)
print(f"VaR Monte Carlo (10g, 95%): ${mc_var:,.2f} | CVaR: ${mc_cvar:,.2f}\n")

# 4. Stress Testing
st = StressTester(port.returns, port.weights, port.initial_value)
print("--- STRESS TEST STORICI ---")
print(st.run_historical_stress().to_string(index=False))
