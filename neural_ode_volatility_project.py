""" 
Advanced Time Series Forecasting with Neural ODEs for Volatility Modeling
=============================================================================
Single-file reference implementation (Python) that:
- Programmatically generates/loads a high-frequency returns series
- Preprocesses data for volatility forecasting
- Implements: Neural ODE volatility model (latent continuous-time state), LSTM baseline, and GARCH(1,1) baseline
- Trains models, evaluates out-of-sample performance (MSE, MAE, directional accuracy), and performs Diebold-Mariano test
- Produces vector-field visualization of the learned continuous dynamics

NOTES:
- This script favors clarity and reproducibility over extreme performance.
- Dependencies: torch, numpy, pandas, matplotlib, scikit-learn, statsmodels
  Optional: torchdiffeq (if installed, code will use it); otherwise a built-in RK4 integrator is used.
- To run on GPU set device to 'cuda' if available.

Usage example:
    python neural_ode_volatility_project.py --epochs 50 --batch_size 64 --use_torchdiffeq False
"""

from __future__ import annotations
import argparse
import os
import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from statsmodels.tsa.arima_process import arma_generate_sample
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.stattools import adfuller

# Optional import for ODE solver
try:
    from torchdiffeq import odeint
    TORCHDIFFEQ_AVAILABLE = True
except Exception:
    TORCHDIFFEQ_AVAILABLE = False

# ------------------------- Utilities -------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def mse(a, b):
    return float(((a - b) ** 2).mean())

def mae(a, b):
    return float((abs(a - b)).mean())

def directional_accuracy(y_true, y_pred):
    # direction of volatility change
    return float(((np.sign(y_true[1:] - y_true[:-1]) == np.sign(y_pred[1:] - y_pred[:-1]))).mean())

def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, alternative: str = 'two-sided') -> Dict[str, float]:
    """
    Simple Diebold-Mariano test implementation for forecast errors e1, e2 (losses/sample)
    This is a lightweight implementation using the DM statistic with Newey-West variance estimator (lag = h-1)
    Returns DM statistic and p-value (approximate).
    """
    d = e1 - e2
    T = len(d)
    d_mean = d.mean()
    # Newey-West like variance with lag h-1
    gamma = [np.cov(d[:-lag], d[lag:])[0, 1] if lag > 0 else np.var(d, ddof=0) for lag in range(0, h)]
    # Simplified variance estimate
    s2 = gamma[0]
    dm_stat = d_mean / math.sqrt(s2 / T + 1e-12)
    # approximate p-value using normal
    if alternative == 'two-sided':
        pval = 2 * (1 - 0.5 * (1 + math.erf(abs(dm_stat) / math.sqrt(2))))
    elif alternative == 'less':
        pval = 0.5 * (1 + math.erf(dm_stat / math.sqrt(2)))
    else:
        pval = 0.5 * (1 - math.erf(dm_stat / math.sqrt(2)))
    return {'dm_stat': dm_stat, 'p_value': pval}


# ------------------------- Data Generation & Preprocessing -------------------------
def generate_synthetic_volatility_data(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic high-frequency returns with stochastic volatility properties.
    We simulate returns r_t = sigma_t * eps_t where log(sigma_t^2) follows AR(1) process.
    Returns a DataFrame with columns: ['returns', 'realized_var'] where realized_var is sigma_t^2 (the variance)
    """
    set_seed(seed)
    phi = 0.98  # persistence in log-variance
    mu = -1.0
    sigma_eta = 0.2
    log_var = np.zeros(n)
    log_var[0] = mu
    for t in range(1, n):
        log_var[t] = mu + phi * (log_var[t-1] - mu) + np.random.normal(scale=sigma_eta)
    vol = np.exp(0.5 * log_var)  # sigma_t
    eps = np.random.normal(size=n)
    returns = vol * eps
    df = pd.DataFrame({'returns': returns, 'realized_var': vol ** 2})
    return df

def preprocess_returns(df: pd.DataFrame, window: int = 5) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Preprocess data for supervised forecasting of future realized variance.
    We'll use past K returns to predict next-step realized variance.
    Outputs X (samples, K), y (samples,), scaler for features.
    """
    returns = df['returns'].values
    realized = df['realized_var'].values
    # simple features: past window returns and their squared returns, plus rolling variance
    X_list, y_list = [], []
    for i in range(window, len(returns) - 1):
        past = returns[i - window:i]
        feat = np.concatenate([past, past ** 2, [np.var(past)]])
        X_list.append(feat)
        y_list.append(realized[i + 1])  # predict next variance
    X = np.stack(X_list)
    y = np.array(y_list).reshape(-1, 1)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X.astype(np.float32), y.astype(np.float32).ravel(), scaler


# ------------------------- Models -------------------------
class GARCH11:
    """Simple GARCH(1,1) implemented via MLE-like iterative update (not exact MLE)"""
    def __init__(self, omega: float = 1e-6, alpha: float = 0.05, beta: float = 0.9):
        self.omega = omega
        self.alpha = alpha
        self.beta = beta

    def fit(self, returns: np.ndarray):
        # initialize var with sample variance
        T = len(returns)
        var = np.zeros(T)
        var[0] = returns.var()
        for t in range(1, T):
            var[t] = self.omega + self.alpha * returns[t - 1] ** 2 + self.beta * var[t - 1]
        self.fitted_var = var
        return self

    def forecast(self, steps: int = 1) -> np.ndarray:
        # simple 1-step ahead forecast from last var
        last_var = self.fitted_var[-1]
        out = np.zeros(steps) + (self.omega + (self.alpha + self.beta) * last_var)
        return out


# Neural ODE components
class ODEFunc(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim),
        )
        # initialize small
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)

    def forward(self, t, x):
        return self.net(x)


class LatentNeuralODE(nn.Module):
    """
    Continuous-time latent state model where latent z evolves via dz/dt = f(z, t)
    Emission: predicts variance (or log-variance) from latent state via a small decoder.
    """
    def __init__(self, input_dim: int, latent_dim: int = 8, hidden: int = 64, use_torchdiffeq: bool = TORCHDIFFEQ_AVAILABLE):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent_dim)
        )
        self.odefunc = ODEFunc(latent_dim, hidden=hidden)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Softplus()  # ensure positive variance
        )
        self.use_torchdiffeq = use_torchdiffeq and TORCHDIFFEQ_AVAILABLE

    def forward(self, x, t_span=torch.tensor([0.0, 1.0])):
        # x: (batch, input_dim)
        batch = x.shape[0]
        z0 = self.encoder(x)  # initial latent at t=0
        # integrate latent from t=0 to t=1
        if self.use_torchdiffeq:
            # odeint returns (time, batch, dim). We'll request two time points.
            t = t_span.to(z0.device)
            zs = odeint(self.odefunc, z0, t)
            z_T = zs[-1]
        else:
            # use RK4 single step integrator from t0 to t1
            z_T = rk4_step(self.odefunc, 0.0, 1.0, z0)
        out = self.decoder(z_T).squeeze(-1)
        return out, z_T


# small RK4 integrator for single-step integration
def rk4_step(f: nn.Module, t0: float, t1: float, z0: torch.Tensor) -> torch.Tensor:
    h = t1 - t0
    k1 = f(t0, z0)
    k2 = f(t0 + h / 2.0, z0 + h * k1 / 2.0)
    k3 = f(t0 + h / 2.0, z0 + h * k2 / 2.0)
    k4 = f(t0 + h, z0 + h * k3)
    z1 = z0 + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return z1


# LSTM baseline
class LSTMForecast(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)


# ------------------------- Training & Evaluation -------------------------
@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    device: str = 'cpu'

def train_neural_ode(X_train, y_train, X_val, y_val, config: TrainConfig, use_torchdiffeq: bool = TORCHDIFFEQ_AVAILABLE) -> Tuple[LatentNeuralODE, Dict[str, Any]]:
    device = torch.device(config.device)
    model = LatentNeuralODE(input_dim=X_train.shape[1], latent_dim=16, hidden=128, use_torchdiffeq=use_torchdiffeq).to(device)
    opt = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []
    Xtr = torch.from_numpy(X_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    Xv = torch.from_numpy(X_val).to(device)
    yv = torch.from_numpy(y_val).to(device)
    n = Xtr.shape[0]
    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, config.batch_size):
            idx = perm[i:i + config.batch_size]
            xb = Xtr[idx]
            yb = ytr[idx]
            pred, _ = model(xb)
            loss = criterion(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= n
        train_losses.append(epoch_loss)
        # val
        model.eval()
        with torch.no_grad():
            predv, _ = model(Xv)
            vloss = criterion(predv, yv).item()
            val_losses.append(vloss)
        if epoch % 10 == 0 or epoch == 1 or epoch == config.epochs:
            print(f"Epoch {epoch}/{config.epochs}  TrainLoss={epoch_loss:.6f}  ValLoss={vloss:.6f}")
    history = {'train_losses': train_losses, 'val_losses': val_losses}
    return model, history

def train_lstm_baseline(X_train, y_train, X_val, y_val, config: TrainConfig) -> Tuple[LSTMForecast, Dict[str, Any]]:
    device = torch.device(config.device)
    # reshape X to (batch, seq, features) -- our original X contains window + window^2 + var (2*window+1)
    seq_len = (X_train.shape[1] - 1) // 2  # approximate
    feat_dim = 2
    # For clarity we'll reshape: first window returns and squared returns as seq of features
    def reshape_for_lstm(X):
        Xr = X.reshape(-1, seq_len, 2)
        return Xr
    Xtr = torch.from_numpy(reshape_for_lstm(X_train)).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    Xv = torch.from_numpy(reshape_for_lstm(X_val)).to(device)
    yv = torch.from_numpy(y_val).to(device)
    model = LSTMForecast(input_dim=2, hidden_dim=64, num_layers=1).to(device)
    opt = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    train_losses, val_losses = [], []
    n = Xtr.shape[0]
    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, config.batch_size):
            idx = perm[i:i + config.batch_size]
            xb = Xtr[idx]
            yb = ytr[idx]
            pred = model(xb)
            loss = criterion(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= n
        train_losses.append(epoch_loss)
        model.eval()
        with torch.no_grad():
            predv = model(Xv)
            vloss = criterion(predv, yv).item()
            val_losses.append(vloss)
        if epoch % 10 == 0 or epoch == 1 or epoch == config.epochs:
            print(f"LSTM Epoch {epoch}/{config.epochs}  TrainLoss={epoch_loss:.6f}  ValLoss={vloss:.6f}")
    return model, {'train_losses': train_losses, 'val_losses': val_losses}


# ------------------------- Evaluation & Visualization -------------------------
def evaluate_models(model_ode: LatentNeuralODE, model_lstm: LSTMForecast, garch: GARCH11, X_test: np.ndarray, y_test: np.ndarray, scaler: StandardScaler, device: str = 'cpu') -> Dict[str, Any]:
    device = torch.device(device)
    # Neural ODE predictions
    model_ode.eval()
    with torch.no_grad():
        X_t = torch.from_numpy(X_test).to(device)
        preds_ode, lat = model_ode(X_t)
        pred_ode = preds_ode.cpu().numpy()
    # LSTM
    model_lstm.eval()
    with torch.no_grad():
        seq_len = (X_test.shape[1] - 1) // 2
        Xl = X_test.reshape(-1, seq_len, 2)
        Xl_t = torch.from_numpy(Xl).to(device)
        pred_l = model_lstm(Xl_t).cpu().numpy()
    # GARCH forecasts (one-step repeated)
    pred_garch = np.zeros_like(y_test)
    # naive using last part of train fitted var
    gv = garch.fitted_var
    last = gv[-1]
    pred_garch[:] = (garch.omega + (garch.alpha + garch.beta) * last)
    # metrics
    metrics = {}
    metrics['ode_mse'] = mse(pred_ode, y_test)
    metrics['lstm_mse'] = mse(pred_l, y_test)
    metrics['garch_mse'] = mse(pred_garch, y_test)
    metrics['ode_mae'] = mae(pred_ode, y_test)
    metrics['lstm_mae'] = mae(pred_l, y_test)
    metrics['garch_mae'] = mae(pred_garch, y_test)
    metrics['ode_diracc'] = directional_accuracy(y_test, pred_ode)
    metrics['lstm_diracc'] = directional_accuracy(y_test, pred_l)
    metrics['garch_diracc'] = directional_accuracy(y_test, pred_garch)
    # Diebold-Mariano comparing ODE vs LSTM on squared error loss
    se_ode = (y_test - pred_ode) ** 2
    se_lstm = (y_test - pred_l) ** 2
    dm = diebold_mariano(se_ode, se_lstm)
    metrics['dm_ode_vs_lstm'] = dm
    return {'metrics': metrics, 'predictions': {'ode': pred_ode, 'lstm': pred_l, 'garch': pred_garch}, 'latent': lat.cpu().numpy()}

def plot_results(y_test, preds: Dict[str, np.ndarray], save_path: str = 'results.png'):
    plt.figure(figsize=(12, 6))
    plt.plot(y_test, label='True variance', alpha=0.8)
    for k, v in preds.items():
        plt.plot(v, label=k)
    plt.legend()
    plt.title('Out-of-sample variance forecasts')
    plt.savefig(save_path, dpi=150)
    plt.close()

def visualize_vector_field(odefunc: ODEFunc, latent_dim: int = 2, save_path: str = 'vector_field.png'):
    # only makes sense when latent_dim == 2
    if latent_dim != 2:
        print('Skipping vector field visualization (latent_dim != 2)')
        return
    grid = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(grid, grid)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)
    with torch.no_grad():
        z = torch.from_numpy(pts)
        vec = odefunc(0.0, z).numpy()
    U = vec[:, 0].reshape(X.shape)
    V = vec[:, 1].reshape(Y.shape)
    plt.figure(figsize=(6, 6))
    plt.quiver(X, Y, U, V)
    plt.title('Learned latent vector field')
    plt.savefig(save_path, dpi=150)
    plt.close()


# ------------------------- Main CLI -------------------------
def main(args):
    set_seed(42)
    device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
    print('Using device:', device)
    df = generate_synthetic_volatility_data(n=args.n)
    # quick stationarity check (ADF)
    adf_p = adfuller(df['returns'].values)[1]
    print('ADF p-value for returns (lower -> stationary):', adf_p)
    X, y, scaler = preprocess_returns(df, window=args.window)
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.3, shuffle=False)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, shuffle=False)
    print('Train/Val/Test sizes:', X_train.shape[0], X_val.shape[0], X_test.shape[0])
    # GARCH baseline
    garch = GARCH11()
    garch.fit(df['returns'].values[:len(X_train)])
    # Training config
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
    # Neural ODE
    model_ode, hist_ode = train_neural_ode(X_train, y_train, X_val, y_val, config, use_torchdiffeq=args.use_torchdiffeq)
    # LSTM baseline
    model_lstm, hist_lstm = train_lstm_baseline(X_train, y_train, X_val, y_val, config)
    # Evaluate
    results = evaluate_models(model_ode, model_lstm, garch, X_test, y_test, scaler, device=device)
    print('Evaluation metrics:')
    for k, v in results['metrics'].items():
        if k == 'dm_ode_vs_lstm':
            print('DM test ODE vs LSTM:', v)
        else:
            print(f"  {k}: {v}")
    # plots
    os.makedirs('outputs', exist_ok=True)
    plot_results(y_test, results['predictions'], save_path=os.path.join('outputs', 'forecasts.png'))
    # visualize vector field if latent_dim ==2
    if isinstance(model_ode.odefunc, ODEFunc) and model_ode.latent_dim == 2:
        visualize_vector_field(model_ode.odefunc, latent_dim=2, save_path=os.path.join('outputs', 'vector_field.png'))
    # Save model weights
    torch.save(model_ode.state_dict(), os.path.join('outputs', 'model_ode.pt'))
    torch.save(model_lstm.state_dict(), os.path.join('outputs', 'model_lstm.pt'))
    # Save brief report
    with open(os.path.join('outputs', 'report.txt'), 'w') as f:
        f.write('Evaluation metrics:\\n')
        for k, v in results['metrics'].items():
            f.write(f\"{k}: {v}\\n\")
    print('Saved outputs to ./outputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=20000, help='Number of synthetic data points')
    parser.add_argument('--window', type=int, default=10, help='Window size for feature construction')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--use_torchdiffeq', type=lambda x: x.lower() in ('true', '1', 'yes'), default=False)
    parser.add_argument('--use_cuda', type=lambda x: x.lower() in ('true', '1', 'yes'), default=False)
    args = parser.parse_args()
    main(args)
