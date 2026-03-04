"""
ACM Term Premium — 실행 스크립트
================================
블룸버그 데이터로 US/UK term premium 추정

사용법:
    1. data/ 폴더에 블룸버그 엑셀 파일을 넣는다
    2. 아래 DATA_FILE, SHEETS 설정을 맞춘다
    3. python run.py 실행
    4. outputs/ 폴더에 결과 CSV 생성됨
"""

import pandas as pd
import numpy as np
from src.acm import ACMTermPremium, prepare_bloomberg_curve
import warnings
import os

warnings.filterwarnings("ignore")

# ==================================================================
# 설정 — 여기만 수정하세요
# ==================================================================

DATA_FILE = "data/미국_UK_1M_5y5y_추가.xlsx"

COUNTRIES = {
    "US": {
        "sheet": "미국",
        "max_maturity": 120,     # 10Y까지 보간 (30Y까지 하려면 360)
    },
    "UK": {
        "sheet": "GBP",
        "max_maturity": 120,
    },
}

N_FACTORS = 5           # PCA factor 수 (원 논문 = 5)
BIAS_CORRECT = True     # Killian (1998) VAR bias correction
ANCHOR_RATE = None      # OIS 앵커 (None이면 안 씀, 예: 0.035 = 3.5%)

# ==================================================================
# 실행
# ==================================================================

def main():
    os.makedirs("outputs", exist_ok=True)

    results = {}

    for country, cfg in COUNTRIES.items():
        print(f"\n{'='*60}")
        print(f"  {country}")
        print(f"{'='*60}")

        # 1. 데이터 전처리
        curve = prepare_bloomberg_curve(
            DATA_FILE,
            sheet_name=cfg["sheet"],
            max_maturity_months=cfg["max_maturity"],
            yield_unit="percent",
        )

        # 2. 모델 추정
        model = ACMTermPremium(
            curve,
            n_factors=N_FACTORS,
            bias_correct=BIAS_CORRECT,
            anchor_rate=ANCHOR_RATE,
        )
        model.summary()

        # 3. 결과 추출
        tp10 = model.get_tp(10, freq="monthly")
        decomp = model.get_decomposition(10)

        # 만기별 TP
        tp_maturities = {}
        for yr in [1, 2, 3, 5, 7, 10]:
            m = yr * 12
            if m <= cfg["max_maturity"]:
                tp_maturities[f"{yr}Y"] = model.get_tp(yr, freq="monthly")

        tp_all = pd.DataFrame(tp_maturities)

        # 4. 저장
        decomp.to_csv(f"outputs/{country}_decomposition.csv")
        tp_all.to_csv(f"outputs/{country}_tp_by_maturity.csv")
        print(f"  → outputs/{country}_decomposition.csv")
        print(f"  → outputs/{country}_tp_by_maturity.csv")

        results[country] = tp10

    # 5. 국가 간 비교
    if len(results) > 1:
        comparison = pd.DataFrame(results).dropna()
        comparison.to_csv("outputs/cross_country_tp10.csv")
        print(f"\n  → outputs/cross_country_tp10.csv")

        print(f"\n{'='*60}")
        print(f"  Cross-Country 10Y Term Premium")
        print(f"{'='*60}")
        print(f"  {'Date':>10s}", end="")
        for c in results:
            print(f"  {c:>8s}", end="")
        if len(results) == 2:
            labels = list(results.keys())
            print(f"  {labels[1]+'-'+labels[0]:>8s}", end="")
        print()
        print(f"  {'-'*(10 + 10*len(results) + 10)}")

        for d in comparison.tail(24).index:
            print(f"  {d.strftime('%Y-%m'):>10s}", end="")
            for c in results:
                print(f"  {comparison.loc[d, c]:>+7.2f}%", end="")
            if len(results) == 2:
                labels = list(results.keys())
                diff = comparison.loc[d, labels[1]] - comparison.loc[d, labels[0]]
                print(f"  {diff:>+7.2f}%", end="")
            print()

    print(f"\n  완료!")


if __name__ == "__main__":
    main()
