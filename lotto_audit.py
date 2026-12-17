"""저장된 추천의 정확한 당첨 확률과 과거 번호 예측력을 오프라인에서 비교한다."""

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from lotto_design import (
    TOTAL, WIN, FIFTH, clique_design, cyclic_design, exact_rates, random_rates, shared_three_design,
)

STRATEGIES = ("covering_uniform", "covering_dirichlet", "covering_anti_pop")
ROOT = Path(__file__).resolve().parent


def saved_groups(path, draw=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r.get("strategy") in (*STRATEGIES, "portfolio")]
    if not rows:
        raise ValueError("커버링 추천 이력이 없습니다.")
    if draw is None:
        draw = max(int(r["target_drw"]) for r in rows)
    groups = {key: [] for key in (*STRATEGIES, "portfolio")}
    for r in rows:
        if int(r["target_drw"]) == draw:
            groups[r["strategy"]].append([int(r[f"num{i}"]) for i in range(1, 7)])
    if not any(groups.values()):
        raise ValueError(f"{draw}회 커버링 추천 이력이 없습니다.")
    return draw, {key: g for key, g in groups.items() if g}


def compare_portfolios(draw=None):
    draw, groups = saved_groups(ROOT / "recommended_history.csv", draw)
    legacy = [g for key in STRATEGIES for g in groups.get(key, [])]
    if sum(key in groups for key in STRATEGIES) > 1 and len(legacy) < 50:
        groups["저장 조합 합계"] = legacy
    groups["완전그래프 배치"] = clique_design()
    groups["3개 고정 대조군"] = shared_three_design()
    groups["순환 배치"] = cyclic_design()
    print(f"{draw}회 저장 조합과 실험안 | 1건 이상 당첨(5등 포함) / 원금 이상 / 순이익")
    for n in sorted({len(games) for games in groups.values()}):
        print(f"\n{n}게임")
        print("무작위 평균", *(f"{p:.5%}" for p in random_rates(n)))
        for name, games in groups.items():
            if len(games) != n:
                continue
            overlaps = Counter(len(set(a) & set(b)) for a, b in combinations(games, 2))
            rates = exact_rates(games)
            print(name, *(f"{p:.5%}" for p in rates),
                  "두 게임의 공통 번호 수별 쌍 수", dict(sorted(overlaps.items())))


def _block_interval(differences, block=20):
    """회차별 Brier 점수 차이를 연속 블록 단위로 재표집한 탐색용 95% 구간."""
    n = len(differences)
    rng = np.random.default_rng(42)
    width = (n + block - 1) // block
    starts = rng.integers(n, size=(2000, width, 1))
    indices = (starts + np.arange(block)).reshape(len(starts), -1)[:, :n] % n
    return np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])


def compare_forecasts(test_draws):
    """번호별 포함 확률을 평가한다. 후보 조합 생성 및 당첨금 조회는 하지 않는다."""
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from lotto_algorithms import fit_dirichlet_ising_params
    from lotto_backtest import NUM_COLS, precompute_rolling_probabilities

    df = pd.read_csv(ROOT / "lotto_history.csv").sort_values("drwNo").reset_index(drop=True)
    if not df["drwNo"].diff().iloc[1:].eq(1).all():
        raise ValueError("회차 중복 또는 누락이 있습니다.")
    df["nums"] = df[NUM_COLS].values.tolist()
    history = df["nums"].tolist()
    if any(len(set(g)) != 6 or not set(g) <= set(range(1, 46)) for g in history):
        raise ValueError("당첨 번호가 유효하지 않습니다.")
    window, lookback = 150, 20
    available = len(df) - window - lookback
    if test_draws == "all":
        test_draws = available
    else:
        test_draws = int(test_draws)
    if not 1 <= test_draws <= available:
        raise ValueError(f"평가 회차 수는 1~{available} 사이로 지정하세요.")

    start = len(df) - test_draws
    print(f"\n{df.drwNo.iloc[start]}~{df.drwNo.iloc[-1]}회 번호별 포함 확률 평가 ({test_draws}회)")
    with threadpool_limits(limits=1):
        targets, ml = precompute_rolling_probabilities(
            df, window_size=window, test_draws=test_draws, lookback=lookback
        )
        predictions = {
            "균등": np.full((test_draws, 45), 6 / 45),
            "ML": np.array([[ml[t][i] for i in range(1, 46)] for t in targets]),
            "Dirichlet": np.array([
                fit_dirichlet_ising_params(history[:t])[2] for t in range(start, len(df))
            ]),
        }
    outcomes = np.zeros_like(predictions["균등"])
    outcomes[np.arange(test_draws)[:, None], np.array(history[start:], dtype=int) - 1] = 1
    baseline = 6 / 45 * (1 - 6 / 45)
    for model, probs in predictions.items():
        scores = ((probs - outcomes) ** 2).mean(axis=1)
        skill = 0.0 if model == "균등" else 1 - scores.mean() / baseline
        print(f"{model} Brier {scores.mean():.8f} | 균등 대비 개선율 {skill:+.3%}")
        if model != "균등" and test_draws >= 100:
            low, high = _block_interval(scores - baseline)
            print(f"  점수 차이(모델 − 균등) 20회 블록 부트스트랩 95% 구간 [{low:+.8f}, {high:+.8f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw", type=int, help="추천 회차 (기본은 최신 커버링 추천)")
    parser.add_argument("--scores", metavar="N", help="별도로 최근 N회 또는 all에 대해 번호별 Brier 점수 평가")
    args = parser.parse_args()
    compare_portfolios(args.draw)
    if args.scores is not None:
        compare_forecasts(args.scores)
