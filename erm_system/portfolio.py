import numpy as np
import pandas as pd
import yfinance as yf

class Portfolio:
    def __init__(self, tickers: list[str], weights: list[float], initial_value: float = 100000.0):
        if not np.isclose(sum(weights), 1.0):
            raise ValueError("La somma dei pesi deve essere uguale a 1.0")
        if len(tickers) != len(weights):
            raise ValueError("Il numero di ticker deve corrispondere al numero di pesi")
            
        self.tickers = tickers
        self.weights = np.array(weights)
        self.initial_value = initial_value
        self.prices = None
        self.returns = None
        self.portfolio_returns = None

    def fetch_data(self, start_date: str, end_date: str):
        """Scarica i prezzi di chiusura aggiustati e calcola i rendimenti logaritmici."""
        data = yf.download(self.tickers, start=start_date, end=end_date, progress=False)['Close']
        # Se c'è un solo ticker, yf restituisce una Series; la convertiamo in DataFrame
        if isinstance(data, pd.Series):
            data = data.to_frame(name=self.tickers[0])
            
        self.prices = data.dropna()
        # Rendimenti logaritmici giornalieri
        self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        # Rendimenti giornalieri del portafoglio pesato
        self.portfolio_returns = self.returns.dot(self.weights)

    def get_summary_stats(self) -> dict:
        """Calcola rendimento atteso, volatilità annualizzata e matrice di covarianza."""
        if self.returns is None:
            raise RuntimeError("Esegui prima fetch_data().")
            
        mean_daily_returns = self.returns.mean()
        cov_matrix = self.returns.cov()
        
        port_return_ann = np.sum(mean_daily_returns * self.weights) * 252
        port_vol_ann = np.sqrt(np.dot(self.weights.T, np.dot(cov_matrix * 252, self.weights)))
        
        return {
            "annual_return": port_return_ann,
            "annual_volatility": port_vol_ann,
            "cov_matrix": cov_matrix,
            "corr_matrix": self.returns.corr()
        }
