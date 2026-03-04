"""
ACM Term Premium Model
======================
Adrian, Crump, Moench (2013) no-arbitrage affine term structure model.

Decomposes sovereign bond yields into:
    yield = risk-neutral yield + term premium

Faithfully replicates the NY Fed ACM methodology.

Reference:
    Adrian, T., Crump, R. K., & Moench, E. (2013).
    "Pricing the Term Structure with Linear Regressions."
    Journal of Financial Economics, 110(1), 110-138.

Usage:
    from src.acm import ACMTermPremium, prepare_bloomberg_curve

    # Option A: Pre-built monthly-maturity data (GSW-style)
    model = ACMTermPremium(curve, n_factors=5)

    # Option B: Bloomberg sparse-maturity data
    curve = prepare_bloomberg_curve("data.xlsx", sheet_name="US")
    model = ACMTermPremium(curve, n_factors=5)

    tp10 = model.get_tp(10, freq="monthly")  # 10Y TP in percent
"""

import numpy as np
import pandas as pd
from numpy.linalg import inv
from sklearn.decomposition import PCA
from scipy.interpolate import CubicSpline
import warnings

warnings.filterwarnings("ignore")


# ==================================================================
# Data Preprocessing
# ==================================================================

def prepare_bloomberg_curve(
    filepath,
    sheet_name=None,
    max_maturity_months=120,
    yield_unit="percent",
):
    """
    Convert Bloomberg zero-coupon yield data to ACM model input format.

    Bloomberg data typically has sparse maturities (3M, 6M, 1Y, 2Y, ...),
    but the ACM model requires consecutive monthly maturities (1, 2, ..., N).
    This function performs cubic spline interpolation to fill the gaps.

    Parameters
    ----------
    filepath : str
        Path to Excel file.
    sheet_name : str, optional
        Sheet name. If None, reads the first sheet.
    max_maturity_months : int
        Maximum maturity to interpolate to (default: 120 = 10Y).
    yield_unit : str
        "percent" if yields are like 5.0 for 5%, "decimal" if 0.05.

    Returns
    -------
    pd.DataFrame
        index = DatetimeIndex (daily)
        columns = 1, 2, ..., max_maturity_months (int)
        values = annualized yield in decimal (e.g. 0.05 = 5%)
    """
    df = pd.read_excel(filepath, sheet_name=sheet_name)
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df[df.index.dayofweek < 5]

    # Parse maturity columns → months
    mat_map = {}
    for c in df.columns:
        c_str = str(c).strip().upper()
        if c_str.endswith("M"):
            mat_map[c] = int(c_str.replace("M", ""))
        elif c_str.endswith("Y") and c_str.replace("Y", "").isdigit():
            mat_map[c] = int(c_str.replace("Y", "")) * 12
        else:
            try:
                mat_map[c] = int(float(c_str))
            except ValueError:
                continue

    df = df[[c for c in df.columns if c in mat_map]]
    df.columns = [mat_map[c] for c in df.columns]
    df = df.sort_index(axis=1)

    if yield_unit == "percent":
        df = df / 100.0

    known_mats = df.columns.values.astype(float)
    target_mats = np.arange(1, max_maturity_months + 1)
    min_known = known_mats.min()

    # Cubic spline interpolation (row by row)
    result = np.full((len(df), len(target_mats)), np.nan)
    for i in range(len(df)):
        y = df.iloc[i].values
        mask = ~np.isnan(y)
        if mask.sum() < 4:
            continue
        cs = CubicSpline(known_mats[mask], y[mask], bc_type="natural")
        interp = cs(target_mats)
        interp[target_mats < min_known] = y[mask][0]  # flat extrapolation
        interp = np.maximum(interp, 1e-6)  # floor at ~0
        result[i] = interp

    df_out = pd.DataFrame(result, index=df.index, columns=target_mats.astype(int))
    return df_out.dropna()


# ==================================================================
# ACM Model
# ==================================================================

class ACMTermPremium:
    """
    Adrian-Crump-Moench (2013) Term Premium Model.

    Estimates a 5-factor no-arbitrage affine term structure model
    using three-step OLS regression, following the NY Fed methodology.

    Parameters
    ----------
    curve : pd.DataFrame
        Annualized zero-coupon yields in decimal (0.05 = 5%).
        - index: DatetimeIndex (daily frequency)
        - columns: consecutive integer maturities in months (1, 2, ..., N)
        Use prepare_bloomberg_curve() if your data has sparse maturities.

    n_factors : int
        Number of principal components (default: 5, same as original paper).

    selected_maturities : list of int, optional
        Maturities to include in excess return regression.
        If None, all maturities are used.

    Attributes
    ----------
    tp : pd.DataFrame
        Term premium estimates (daily, decimal). Columns = maturities.
    model_yields : pd.DataFrame
        Model-implied fitted yields.
    rn_yields : pd.DataFrame
        Risk-neutral yields (no term premium).
    phi : np.array
        VAR(1) transition matrix (P-measure).
    phi_star : np.array
        VAR(1) transition matrix (Q-measure).
    lambda0, lambda1 : np.array
        Market price of risk parameters.
    """

    def __init__(self, curve, n_factors=5, selected_maturities=None,
                 anchor_rate=None, bias_correct=False, n_bootstrap=1000):
        """
        Parameters
        ----------
        curve : pd.DataFrame
            Annualized zero-coupon yields in decimal.
        n_factors : int
            Number of principal components (default: 5).
        selected_maturities : list of int, optional
            Maturities for excess return regression.
        anchor_rate : float, optional
            Long-run neutral rate anchor (annualized, decimal).
            e.g. 0.035 for 3.5%. If provided, the risk-neutral yield
            is computed using this value as the long-run short rate
            instead of the sample-estimated delta0. This corrects for
            sample-length bias when comparing across countries.
            Recommended: use OIS 5y5y forward rate for each country.
        bias_correct : bool
            If True, apply Killian (1998) bootstrap bias correction
            to the VAR(1) transition matrix Φ. This corrects for
            downward bias in persistence estimates from short samples,
            improving the accuracy of term premium dynamics.
        n_bootstrap : int
            Number of bootstrap replications for bias correction
            (default: 1000). Only used if bias_correct=True.
        """
        self.n_factors = n_factors
        self.curve = curve
        self.selected_maturities = selected_maturities or curve.columns.tolist()
        self.anchor_rate = anchor_rate
        self.bias_correct = bias_correct

        self.curve_monthly = curve.resample("ME").mean()
        self.t_d = curve.shape[0]
        self.t_m = self.curve_monthly.shape[0] - 1
        self.n = curve.shape[1]

        # PCA
        (self.pc_factors_m, self.pc_factors_d,
         self.pc_loadings, self.pc_explained) = self._estimate_pca()

        # Excess returns
        self.rx_m = self._compute_excess_returns()

        # Step 1: VAR(1)
        self.mu, self.phi, self.Sigma, self.v, self.s0 = self._estimate_var()

        # Bias correction (Killian 1998)
        if bias_correct:
            self.phi_ols = self.phi.copy()
            self.phi, self.bias = self._killian_bias_correction(n_bootstrap)
            # Recompute residuals with corrected Φ
            X = self.pc_factors_m.T.values
            self.v = X[:, 1:] - self.phi @ X[:, :-1]
            self.Sigma = self.v @ self.v.T / (self.t_m - 1)
            self.s0 = np.cov(self.v).reshape(-1, 1)

        # Step 2: Excess return regression
        self.beta, self.omega, self.beta_star = self._excess_return_regression()

        # Step 3: Risk price
        (self.lambda0, self.lambda1,
         self.mu_star, self.phi_star) = self._estimate_risk_price()

        # Short rate equation
        self.delta0, self.delta1 = self._short_rate_equation()

        # Affine coefficients
        self.A, self.B = self._affine_coefficients(self.lambda0, self.lambda1)

        # Risk-neutral coefficients (with optional anchor)
        if anchor_rate is not None:
            self.delta0_rn = anchor_rate / 12.0  # annualized → monthly
            self.A_rn, self.B_rn = self._affine_rn_anchored(self.delta0_rn)
        else:
            self.delta0_rn = self.delta0
            self.A_rn, self.B_rn = self._affine_coefficients(
                np.zeros_like(self.lambda0), np.zeros_like(self.lambda1)
            )

        # Yields & term premium
        self.model_yields = self._compute_yields(self.A, self.B)
        self.rn_yields = self._compute_yields(self.A_rn, self.B_rn)
        self.tp = self.model_yields - self.rn_yields

    # --- PCA (skip first 2 maturities, normalize to unit variance) ---
    def _estimate_pca(self):
        curve_m_cut = self.curve_monthly.iloc[:, 2:]
        curve_d_cut = self.curve.iloc[:, 2:]

        mean_yields = curve_m_cut.mean()
        curve_m_dm = curve_m_cut - mean_yields
        curve_d_dm = curve_d_cut - mean_yields

        pca = PCA(n_components=self.n_factors)
        pca.fit(curve_m_dm)

        col_names = [f"PC{i+1}" for i in range(self.n_factors)]
        loadings = pd.DataFrame(
            pca.components_.T, columns=col_names, index=curve_m_dm.columns
        )

        factors_m = curve_m_dm @ loadings
        sigma_f = factors_m.std()
        factors_m = factors_m / sigma_f
        loadings = loadings / sigma_f

        sign = np.sign(loadings.mean())
        loadings = loadings * sign
        factors_m = factors_m * sign

        factors_d = curve_d_dm @ loadings

        explained = pd.Series(
            pca.explained_variance_ratio_, index=col_names, name="explained_var"
        )
        return factors_m, factors_d, loadings, explained

    # --- Excess returns (log-price based) ---
    def _compute_excess_returns(self):
        ttm = np.arange(1, self.n + 1) / 12.0
        log_prices = -self.curve_monthly * ttm
        rf = -log_prices.iloc[:, 0].shift(1)
        rx = (
            log_prices - log_prices.shift(1, axis=0).shift(-1, axis=1)
        ).subtract(rf, axis=0)
        rx = rx.shift(1, axis=1)
        rx = rx.dropna(how="all", axis=0)
        rx[rx.columns[0]] = 0
        return rx

    # --- Step 1: VAR(1) with mu forced to zero ---
    def _estimate_var(self):
        X = self.pc_factors_m.T.values
        X_lhs = X[:, 1:]
        X_rhs = np.vstack([np.ones((1, self.t_m)), X[:, :-1]])

        var_coeffs = X_lhs @ np.linalg.pinv(X_rhs)
        phi = var_coeffs[:, 1:]

        mu = np.zeros((self.n_factors, 1))
        var_coeffs[:, 0] = 0

        v = X_lhs - var_coeffs @ X_rhs
        Sigma = v @ v.T / (self.t_m - 1)
        s0 = np.cov(v).reshape(-1, 1)

        return mu, phi, Sigma, v, s0

    # --- Killian (1998) bootstrap bias correction ---
    def _killian_bias_correction(self, n_bootstrap=1000, seed=42):
        """
        Bootstrap bias correction for VAR(1) transition matrix.

        Short samples cause downward bias in Φ eigenvalues, making
        factors appear less persistent than they are. This corrects
        the bias using the bootstrap procedure of Killian (1998).

        Returns
        -------
        phi_corrected : np.array (K, K)
        bias : np.array (K, K)
        """
        rng = np.random.RandomState(seed)
        X = self.pc_factors_m.T.values  # (K, T+1)
        K, T1 = X.shape
        T = T1 - 1
        phi_ols = self.phi_ols

        # OLS residuals
        V_ols = X[:, 1:] - phi_ols @ X[:, :-1]

        # Bootstrap
        phi_boot_sum = np.zeros_like(phi_ols)
        for _ in range(n_bootstrap):
            idx = rng.randint(0, T, size=T)
            V_star = V_ols[:, idx]

            X_star = np.zeros((K, T1))
            X_star[:, 0] = X[:, 0]
            for t in range(T):
                X_star[:, t + 1] = phi_ols @ X_star[:, t] + V_star[:, t]

            X_s_lhs = X_star[:, 1:]
            X_s_rhs = X_star[:, :-1]
            phi_star = X_s_lhs @ X_s_rhs.T @ inv(X_s_rhs @ X_s_rhs.T)
            phi_boot_sum += phi_star

        bias = phi_boot_sum / n_bootstrap - phi_ols
        phi_corrected = phi_ols - bias

        # Stationarity check
        max_eig = np.max(np.abs(np.linalg.eig(phi_corrected)[0]))
        if max_eig >= 1.0:
            for alpha in np.arange(0.99, 0.0, -0.01):
                phi_adj = alpha * phi_corrected + (1 - alpha) * phi_ols
                if np.max(np.abs(np.linalg.eig(phi_adj)[0])) < 1.0:
                    phi_corrected = phi_adj
                    break

        return phi_corrected, bias

    # --- Step 2: Excess return regression (includes VAR residuals) ---
    def _excess_return_regression(self):
        rx = self.rx_m[self.selected_maturities].values
        X = self.pc_factors_m.T.values[:, :-1]
        Z = np.vstack([np.ones((1, self.t_m)), X, self.v]).T

        abc = inv(Z.T @ Z) @ (Z.T @ rx)
        E = rx - Z @ abc
        omega = np.var(E.reshape(-1, 1)) * np.eye(len(self.selected_maturities))

        abc = abc.T
        beta = abc[:, -self.n_factors:]

        n_sel = len(self.selected_maturities)
        beta_star = np.zeros((n_sel, self.n_factors ** 2))
        for i in range(n_sel):
            beta_star[i, :] = np.kron(beta[i, :], beta[i, :])

        return beta, omega, beta_star

    # --- Step 3: Risk price with orthogonalization & convexity ---
    def _estimate_risk_price(self):
        rx = self.rx_m[self.selected_maturities]
        factors = np.hstack([
            np.ones((self.t_m, 1)),
            self.pc_factors_m.iloc[:-1].values,
        ])

        v_proj = self.v.T @ np.linalg.pinv(self.v @ self.v.T) @ self.v
        factors = factors - v_proj @ factors

        adjustment = self.beta_star @ self.s0 + np.diag(self.omega).reshape(-1, 1)
        rx_adjusted = rx.values + 0.5 * np.tile(adjustment, (1, self.t_m)).T

        Y = (inv(factors.T @ factors) @ factors.T @ rx_adjusted).T
        X = self.beta
        Lambda = inv(X.T @ X) @ X.T @ Y

        lambda0 = Lambda[:, 0]
        lambda1 = Lambda[:, 1:]
        mu_star = self.mu.reshape(-1) - lambda0
        phi_star = self.phi - lambda1

        return lambda0, lambda1, mu_star, phi_star

    # --- Short rate equation ---
    def _short_rate_equation(self):
        r1 = self.curve_monthly.iloc[:, 0] / 12.0
        X = self.pc_factors_m.copy()
        X.insert(0, "const", 1.0)
        Delta = inv(X.T @ X) @ X.T @ r1
        delta0 = Delta.iloc[0]
        delta1 = Delta.iloc[1:].values
        return delta0, delta1

    # --- Affine recursion ---
    def _affine_coefficients(self, lambda0, lambda1):
        lambda0 = lambda0.reshape(-1, 1)
        A = np.zeros(self.n)
        B = np.zeros((self.n, self.n_factors))

        A[0] = -self.delta0
        B[0, :] = -self.delta1

        for n in range(1, self.n):
            Bpb = np.kron(B[n - 1, :], B[n - 1, :])
            s0term = 0.5 * (Bpb @ self.s0 + self.omega[0, 0])
            A[n] = (
                A[n - 1]
                + B[n - 1, :] @ (self.mu - lambda0)
                + s0term
                + A[0]
            )[0]
            B[n, :] = B[n - 1, :] @ (self.phi - lambda1) + B[0, :]

        return A, B

    # --- Risk-neutral affine coefficients with anchored delta0 ---
    def _affine_rn_anchored(self, delta0_anchored):
        """
        Compute risk-neutral (lambda=0) affine coefficients,
        but replacing delta0 with an external anchor value.
        This shifts the long-run level of the risk-neutral yield
        without changing the dynamics.
        """
        A = np.zeros(self.n)
        B = np.zeros((self.n, self.n_factors))
        mu_flat = self.mu.flatten()

        A[0] = -delta0_anchored
        B[0, :] = -self.delta1

        for n in range(1, self.n):
            Bpb = np.kron(B[n - 1, :], B[n - 1, :])
            s0term = 0.5 * (float((Bpb @ self.s0).item()) + self.omega[0, 0])
            A[n] = float(
                A[n - 1]
                + B[n - 1, :] @ mu_flat
                + s0term
                + A[0]
            )
            B[n, :] = B[n - 1, :] @ self.phi + B[0, :]

        return A, B

    # --- Compute yields ---
    def _compute_yields(self, A, B):
        A = A.reshape(-1, 1)
        multiplier = np.tile(
            self.curve.columns.values / 12.0, (self.t_d, 1)
        ).T
        yields_arr = -(
            (np.tile(A, (1, self.t_d)) + B @ self.pc_factors_d.values.T)
            / multiplier
        ).T
        return pd.DataFrame(
            yields_arr, index=self.curve.index, columns=self.curve.columns
        )

    # ==================================================================
    # Public API
    # ==================================================================

    def get_tp(self, maturity_years=10, freq="daily"):
        """
        Get term premium for a given maturity.

        Parameters
        ----------
        maturity_years : int
            Maturity in years (e.g. 10 for 10Y).
        freq : str
            "daily" or "monthly".

        Returns
        -------
        pd.Series
            Term premium in percent (e.g. 1.5 = 1.5%).
        """
        mat_months = maturity_years * 12
        if mat_months not in self.tp.columns:
            available = [c for c in self.tp.columns if c % 12 == 0]
            raise ValueError(
                f"Maturity {mat_months}M not available. "
                f"Available annual: {[c//12 for c in available]}Y"
            )
        tp = self.tp[mat_months] * 100
        if freq == "monthly":
            tp = tp.resample("ME").last().dropna()
        return tp

    def get_decomposition(self, maturity_years=10, freq="monthly"):
        """
        Decompose yield into risk-neutral yield + term premium.

        Returns
        -------
        pd.DataFrame
            Columns: yield_actual, yield_fitted, risk_neutral, term_premium
            All in percent.
        """
        m = maturity_years * 12
        df = pd.DataFrame({
            "yield_actual": self.curve[m] * 100,
            "yield_fitted": self.model_yields[m] * 100,
            "risk_neutral": self.rn_yields[m] * 100,
            "term_premium": self.tp[m] * 100,
        })
        if freq == "monthly":
            df = df.resample("ME").last().dropna()
        return df

    def summary(self):
        """Print model summary."""
        eig_P = np.sort(np.abs(np.linalg.eig(self.phi)[0]))[::-1]
        eig_Q = np.sort(np.abs(np.linalg.eig(self.phi_star)[0]))[::-1]
        tp10 = self.get_tp(10, "monthly")

        print(f"ACM Term Premium Model Summary")
        print(f"{'='*45}")
        print(f"  Factors:       {self.n_factors}")
        print(f"  Maturities:    {self.n} (months)")
        print(f"  Sample:        {self.curve.index[0].date()} ~ "
              f"{self.curve.index[-1].date()}")
        print(f"  Observations:  {self.t_d} daily, "
              f"{self.t_m+1} monthly")
        if self.anchor_rate is not None:
            print(f"  Anchor rate:   {self.anchor_rate*100:.2f}% "
                  f"(model delta0: {self.delta0*12*100:.2f}%)")
        else:
            print(f"  Anchor rate:   None (using model delta0: "
                  f"{self.delta0*12*100:.2f}%)")
        if self.bias_correct:
            eig_ols = np.sort(np.abs(np.linalg.eig(self.phi_ols)[0]))[::-1]
            print(f"  Bias correct:  ON (Killian 1998)")
            print(f"  phi |eig| OLS: "
                  f"{', '.join(f'{v:.4f}' for v in eig_ols)}")
        else:
            print(f"  Bias correct:  OFF")
        print(f"  PCA explained: "
              f"{', '.join(f'{v:.1%}' for v in self.pc_explained.values)}")
        print(f"  phi |eig| (P): "
              f"{', '.join(f'{v:.4f}' for v in eig_P)}")
        print(f"  phi*|eig| (Q): "
              f"{', '.join(f'{v:.4f}' for v in eig_Q)}")
        print(f"  10Y TP latest: {tp10.iloc[-1]:+.2f}%")
        print(f"  10Y TP range:  [{tp10.min():.2f}%, {tp10.max():.2f}%]")


# ==================================================================
# Killian (1998) Bootstrap Bias Correction
# ==================================================================

def killian_bias_correction(X, phi_hat, n_bootstrap=5000, seed=42):
    """
    Killian (1998) bootstrap bias correction for VAR(1).

    Short-sample OLS estimates of VAR(1) coefficients are biased
    downward (persistence is underestimated). This corrects the bias
    using bootstrap resampling of VAR residuals.

    Parameters
    ----------
    X : np.array (K x T+1)
        Factor time series (demeaned, mu=0).
    phi_hat : np.array (K x K)
        OLS-estimated transition matrix.
    n_bootstrap : int
        Number of bootstrap replications (default: 5000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    phi_corrected : np.array (K x K)
        Bias-corrected transition matrix.
    bias : np.array (K x K)
        Estimated bias (mean(Φ_boot) - Φ_hat).
    """
    K, T_plus1 = X.shape
    T = T_plus1 - 1

    # OLS residuals
    V_hat = X[:, 1:] - phi_hat @ X[:, :-1]

    rng = np.random.RandomState(seed)
    phi_boot = np.zeros((n_bootstrap, K, K))

    for b in range(n_bootstrap):
        idx = rng.randint(0, T, size=T)
        V_star = V_hat[:, idx]

        X_star = np.zeros((K, T_plus1))
        X_star[:, 0] = X[:, 0]
        for t in range(T):
            X_star[:, t + 1] = phi_hat @ X_star[:, t] + V_star[:, t]

        phi_boot[b] = X_star[:, 1:] @ np.linalg.pinv(X_star[:, :-1])

    bias = phi_boot.mean(axis=0) - phi_hat
    phi_corrected = phi_hat - bias

    # Enforce stationarity
    max_eig = np.max(np.abs(np.linalg.eig(phi_corrected)[0]))
    if max_eig >= 1.0:
        for delta in np.arange(0.01, 1.01, 0.01):
            phi_try = phi_hat - (1 - delta) * bias
            if np.max(np.abs(np.linalg.eig(phi_try)[0])) < 1.0:
                phi_corrected = phi_try
                break

    return phi_corrected, bias


class ACMBiasCorrected(ACMTermPremium):
    """
    ACM Term Premium with Killian (1998) VAR bias correction.

    Identical to ACMTermPremium except Step 1: the VAR(1) transition
    matrix Φ is bias-corrected using bootstrap resampling before
    proceeding to Steps 2-3.

    This addresses the downward bias in persistence estimates from
    short samples, which causes term premium to be overestimated.

    Parameters
    ----------
    curve : pd.DataFrame
        Same as ACMTermPremium.
    n_factors : int
        Number of PCA factors (default: 5).
    anchor_rate : float, optional
        Long-run neutral rate anchor (annualized, decimal).
    n_bootstrap : int
        Number of bootstrap replications for bias correction
        (default: 5000).

    Example
    -------
    model = ACMBiasCorrected(curve, n_factors=5, n_bootstrap=5000)
    tp10 = model.get_tp(10, freq="monthly")
    """

    def __init__(self, curve, n_factors=5, selected_maturities=None,
                 anchor_rate=None, n_bootstrap=5000):
        self.n_bootstrap = n_bootstrap
        super().__init__(
            curve, n_factors=n_factors,
            selected_maturities=selected_maturities,
            anchor_rate=anchor_rate,
        )

    def _estimate_var(self):
        """Override: VAR(1) with Killian bias correction on Φ."""
        X = self.pc_factors_m.T.values
        X_lhs = X[:, 1:]
        X_rhs = np.vstack([np.ones((1, self.t_m)), X[:, :-1]])

        var_coeffs = X_lhs @ np.linalg.pinv(X_rhs)
        phi_ols = var_coeffs[:, 1:]

        mu = np.zeros((self.n_factors, 1))

        # Bias correction
        phi_corrected, bias = killian_bias_correction(
            X, phi_ols, n_bootstrap=self.n_bootstrap,
        )

        # Residuals with corrected Φ
        v = X_lhs - phi_corrected @ X[:, :-1]
        Sigma = v @ v.T / (self.t_m - 1)
        s0 = np.cov(v).reshape(-1, 1)

        return mu, phi_corrected, Sigma, v, s0
