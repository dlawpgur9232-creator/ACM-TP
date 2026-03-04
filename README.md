# ACM Term Premium Model

Python implementation of the **Adrian-Crump-Moench (2013)** no-arbitrage affine term structure model, used by the NY Fed to estimate term premiums in sovereign bond yields.

## What is Term Premium?

Long-term bond yields can be decomposed into two components:

```
Yield = Risk-Neutral Yield + Term Premium
```

- **Risk-Neutral Yield**: expected path of future short-term rates
- **Term Premium**: compensation investors demand for holding long-term bonds instead of rolling over short-term bonds

## Model Overview

The ACM model uses a 5-factor no-arbitrage affine term structure framework:

1. **PCA** on the yield curve to extract 5 factors (level, slope, curvature, ...)
2. **VAR(1)** on factors to model dynamics under the physical (P) measure
3. **Excess return regression** to extract market prices of risk
4. **Affine recursion** to compute model-implied and risk-neutral yields
5. **Term Premium** = model-implied yield − risk-neutral yield

This implementation faithfully replicates the [NY Fed methodology](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs#/overview), validated against the original [pyacm](https://github.com/gusamarante/pyacm) code with **correlation = 1.0, RMSE = 0.0 bps**.

## Quick Start

```bash
pip install -r requirements.txt
python run_example.py
```

## Usage

### Option A: GSW-style Data (consecutive monthly maturities)

If you have yield data with maturities 1, 2, 3, ..., 120 months (like the [GSW dataset](https://www.federalreserve.gov/pubs/feds/2006/200628/200628abs.html)):

```python
from src.acm import ACMTermPremium

import pandas as pd

df = pd.read_csv("data/sample/us_gsw_sample.csv", index_col=0, parse_dates=True)
df.columns = [int(c) for c in df.columns]
df = df / 100.0  # percent → decimal

model = ACMTermPremium(df, n_factors=5)
model.summary()

tp10 = model.get_tp(10, freq="monthly")  # 10Y term premium in %
```

### Option B: Bloomberg-style Data (sparse maturities)

If your data has sparse maturities like 3M, 6M, 1Y, 2Y, ..., 10Y, 15Y, 20Y, 30Y:

```python
from src.acm import ACMTermPremium, prepare_bloomberg_curve

# Interpolates sparse maturities → consecutive monthly via cubic spline
curve = prepare_bloomberg_curve(
    "data/your_data.xlsx",
    sheet_name="US",
    max_maturity_months=120,
    yield_unit="percent",
)

model = ACMTermPremium(curve, n_factors=5)
tp10 = model.get_tp(10, freq="monthly")
```

### Multi-Country Comparison

```python
countries = {"US": "미국", "UK": "GBP", "DE": "EUR"}
results = {}

for label, sheet in countries.items():
    curve = prepare_bloomberg_curve("data/yields.xlsx", sheet_name=sheet)
    model = ACMTermPremium(curve, n_factors=5)
    results[label] = model.get_tp(10, freq="monthly")

comparison = pd.DataFrame(results)
```

### Full Yield Decomposition

```python
decomp = model.get_decomposition(maturity_years=10, freq="monthly")
# Returns: yield_actual, yield_fitted, risk_neutral, term_premium (all in %)
```

## Data Requirements

| Format | Columns | Values | Example |
|--------|---------|--------|---------|
| GSW-style | `1, 2, 3, ..., 120` (months) | Annualized yield (%) | US Fed GSW curve |
| Bloomberg | `3M, 6M, 1Y, 2Y, ..., 30Y` | Annualized yield (%) | BBG zero coupon |

- **Index**: Daily dates (DatetimeIndex)
- **Minimum history**: 10+ years recommended (15+ ideal)
- **Frequency**: Daily (model resamples to monthly internally)

## Project Structure

```
acm-term-premium/
├── src/
│   ├── __init__.py
│   └── acm.py              # Core model (ACMTermPremium + prepare_bloomberg_curve)
├── data/
│   └── sample/
│       └── us_gsw_sample.csv  # Sample GSW data (2009-2014)
├── outputs/                 # Generated results go here
├── run_example.py           # Usage examples
├── requirements.txt
└── README.md
```

## Implementation Details

Key design choices matching the original NY Fed methodology:

| Step | Detail |
|------|--------|
| **VAR(1) constant** | Forced to zero (μ = 0) |
| **PCA** | First 2 maturities excluded; factors normalized to unit variance |
| **Monthly resampling** | Monthly mean (not end-of-month) |
| **Excess return regression** | VAR residuals included as regressors |
| **Risk price estimation** | Factors orthogonalized against VAR residuals |
| **Convexity adjustment** | Kronecker product + measurement error correction |
| **Term premium** | Model-implied yield minus risk-neutral yield |

## Validation

Tested against [pyacm](https://github.com/gusamarante/pyacm) (original author's implementation) using the GSW dataset (1961–2014):

| Metric | Value |
|--------|-------|
| Correlation | **1.000000** |
| Mean bias | **0.0 bps** |
| RMSE | **0.0 bps** |

## Caveats

- **Sample length matters**: The model is sensitive to sample period. Using 2000–present vs 1961–present can shift term premium levels by ~100-150 bps due to different long-run mean estimates. Trend and direction remain consistent.
- **Interpolation**: When using sparse Bloomberg maturities, cubic spline interpolation introduces approximation error (typically < 2 bps at known maturities).
- **Short-end extrapolation**: Maturities below the shortest observed tenor (e.g., 1M, 2M when 3M is the shortest) use flat extrapolation.

## References

- Adrian, T., Crump, R. K., & Moench, E. (2013). [Pricing the Term Structure with Linear Regressions](https://doi.org/10.1016/j.jfineco.2013.04.009). *Journal of Financial Economics*, 110(1), 110–138.
- [NY Fed ACM Term Premium Data](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs)
- [pyacm](https://github.com/gusamarante/pyacm) — Reference implementation by Gustavo Amarante

## License

MIT
