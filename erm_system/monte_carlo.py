import numpy as np
import pandas as pd

class MonteCarloSimulator:
    def __init__(self, returns: pd.DataFrame, weights: np.ndarray, initial_value: float):
        self.returns = returns
        self.weights = weights
        self.initial_value = initial_value

    def run_simulation(self, days: int = 30, num_simulations: int = 10000, seed: int = 42) -> np.ndarray:
        """
        Simula le traiettorie future del portafoglio usando Cholesky.
        Restituisce una matrice di dimensione (days + 1, num_simulations).
        """
        np.random.seed(seed)
        num_assets = len(self.weights)
        
        mean_returns = self.returns.mean().values
        cov_matrix = self.returns.cov().values
        
        # Decomposizione di Cholesky della matrice di covarianza
        L = np.linalg.cholesky(cov_matrix)
        
        # Array per salvare l'andamento del valore del portafoglio
        portfolio_paths = np.zeros((days + 1, num_simulations))
        portfolio_paths[0] = self.initial_value
        
        # Allocazione iniziale in dollari per ciascun asset
        asset_values = np.tile(self.initial_value * self.weights, (num_simulations, 1)).T  # shape: (num_assets, num_sim)

        for t in range(1, days + 1):
            # Shock casuali standard indipendenti: shape (num_assets, num_simulations)
            Z = np.random.normal(0, 1, size=(num_assets, num_simulations))
            # Applicazione della correlazione tramite Cholesky
            correlated_shocks = L @ Z
            
            # Moto Browniano Geometrico (GBM) giornaliero
            drift = (mean_returns - 0.5 * np.diag(cov_matrix))[:, np.newaxis]
            daily_returns = np.exp(drift + correlated_shocks)
            
            asset_values = asset_values * daily_returns
            portfolio_paths[t] = np.sum(asset_values, axis=0)
            
        return portfolio_paths
