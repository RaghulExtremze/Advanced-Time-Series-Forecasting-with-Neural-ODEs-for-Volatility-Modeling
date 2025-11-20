
# Advanced Time Series Forecasting with Neural ODEs for Volatility Modeling

This repository contains a single-file reference implementation for forecasting realized variance (volatility)
using a **Latent Neural ODE** model, and baseline comparisons with an **LSTM** and a **GARCH(1,1)** model.

## Contents
- `neural_ode_volatility_project.py` - Main script: data generation, preprocessing, model definitions, training, evaluation and visualization.
- `requirements.txt` - Python dependencies.
- `README.md` - This file.
- `.gitignore` - Common ignores for Python projects.
- `LICENSE` - MIT License.

## Quickstart

1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the training script (example):
```bash
python neural_ode_volatility_project.py --epochs 30 --batch_size 128 --use_torchdiffeq False
```

3. Output files will be written to `./outputs/`:
- `forecasts.png` - plot comparing true vs predicted variances.
- `report.txt` - evaluation metrics.
- `model_ode.pt`, `model_lstm.pt` - saved model weights.

## Notes & Next steps
- `torchdiffeq` is optional; the script uses a RK4 integrator if `torchdiffeq` is not installed.
- For real-world usage, adapt preprocessing for your dataset, add hyperparameter tuning and more robust statistical tests.
- Consider reducing `--n` or using GPU for faster experiments.

License: MIT
