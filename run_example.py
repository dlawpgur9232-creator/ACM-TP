"""
Example: Run ACM Term Premium Model
====================================

Two ways to use:

1. With GSW-style data (consecutive monthly maturities 1~120)
   → Feed directly to ACMTermPremium

2. With Bloomberg-style data (sparse maturities like 3M, 6M, 1Y, 2Y, ...)
   → Use prepare_bloomberg_curve() first to interpolate
"""

import pandas as pd
from src.acm import ACMTermPremium, prepare_bloomberg_curve


def run_with_gsw_data():
    """
    Example with GSW (Gürkaynak-Sack-Wright) style data.
    Data has columns: 1, 2, 3, ..., 120 (monthly maturities).
    Values are annualized zero-coupon yields in percent.
    """
    print("=" * 60)
    print("  Example 1: GSW-style data (consecutive monthly maturities)")
    print("=" * 60)

    # Load data
    df = pd.read_csv("data/sample/us_gsw_sample.csv", index_col=0, parse_dates=True)
    df.columns = [int(c) for c in df.columns]
    df = df / 100.0  # percent → decimal

    print(f"  Data: {df.shape[0]} days, maturities 1~{df.columns[-1]} months")

    # Run model
    model = ACMTermPremium(df, n_factors=5)
    model.summary()

    # Get 10Y term premium
    tp10 = model.get_tp(10, freq="monthly")
    print(f"\n  10Y TP (last 6 months):")
    for date, val in tp10.tail(6).items():
        print(f"    {date.strftime('%Y-%m')}: {val:+.2f}%")

    # Get full decomposition
    decomp = model.get_decomposition(10)
    decomp.to_csv("outputs/us_gsw_decomposition.csv")
    print(f"\n  Saved: outputs/us_gsw_decomposition.csv")

    return model


def run_with_bloomberg_data():
    """
    Example with Bloomberg-style data.
    Data has columns: 3M, 6M, 1Y, 2Y, 3Y, ..., 10Y, 15Y, 20Y, 30Y
    prepare_bloomberg_curve() interpolates to monthly maturities.
    """
    print("\n" + "=" * 60)
    print("  Example 2: Bloomberg-style data (sparse maturities)")
    print("=" * 60)

    # Step 1: Interpolate sparse → consecutive monthly maturities
    curve = prepare_bloomberg_curve(
        filepath="data/your_bloomberg_data.xlsx",
        sheet_name="US",           # sheet name in Excel
        max_maturity_months=120,   # interpolate up to 10Y
        yield_unit="percent",      # data is in percent (5.0 = 5%)
    )

    # Step 2: Run model
    model = ACMTermPremium(curve, n_factors=5)
    model.summary()

    # Step 3: Get results
    tp10 = model.get_tp(10, freq="monthly")

    # Save
    decomp = model.get_decomposition(10)
    decomp.to_csv("outputs/bloomberg_decomposition.csv")

    return model


def run_multi_country():
    """
    Example: Compare term premiums across countries.
    Assumes Bloomberg data with one sheet per country.
    """
    print("\n" + "=" * 60)
    print("  Example 3: Multi-country comparison")
    print("=" * 60)

    countries = {
        "US": "미국",
        "UK": "GBP",
        # "DE": "EUR",
        # "JP": "JPY",
        # "KR": "KRW",
    }

    results = {}

    for label, sheet in countries.items():
        print(f"\n  [{label}] Processing...")
        try:
            curve = prepare_bloomberg_curve(
                filepath="data/your_bloomberg_data.xlsx",
                sheet_name=sheet,
                max_maturity_months=120,
                yield_unit="percent",
            )
            model = ACMTermPremium(curve, n_factors=5)
            tp10 = model.get_tp(10, freq="monthly")
            results[label] = tp10
            print(f"    Latest 10Y TP: {tp10.iloc[-1]:+.2f}%")
        except Exception as e:
            print(f"    Error: {e}")

    # Combine and save
    if results:
        comparison = pd.DataFrame(results)
        comparison.to_csv("outputs/multi_country_tp10.csv")
        print(f"\n  Saved: outputs/multi_country_tp10.csv")

        # Print comparison table
        print(f"\n  {'Date':>10s}", end="")
        for label in results:
            print(f"  {label:>8s}", end="")
        print()
        print(f"  {'-' * (10 + 10 * len(results))}")
        for date in comparison.tail(6).index:
            print(f"  {date.strftime('%Y-%m'):>10s}", end="")
            for label in results:
                val = comparison.loc[date, label]
                print(f"  {val:>+7.2f}%", end="")
            print()


if __name__ == "__main__":
    # Run Example 1 (works out of the box with sample data)
    model = run_with_gsw_data()

    # Uncomment below when you have Bloomberg data:
    # run_with_bloomberg_data()
    # run_multi_country()
