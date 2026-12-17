"""6/45 고정 예산 설계와 추첨 결과 전수 계산."""

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np


TOTAL = comb(45, 6)
FIFTH = comb(6, 3) * comb(39, 3)
WIN = sum(comb(6, k) * comb(39, 6 - k) for k in range(3, 7))


def random_rates(n):
    """서로 다른 n게임을 균등하게 뽑았을 때의 평균. 4등 이상은 구매액 초과로 가정."""
    if not 1 <= n < 50:
        raise ValueError("1~49게임만 지원합니다.")
    total = comb(TOTAL, n)

    def no_high_at_most(j):
        return sum(comb(FIFTH, i) * comb(TOTAL - WIN, n - i) for i in range(j + 1))

    return (
        1 - no_high_at_most(0) / total,
        1 - no_high_at_most((n - 1) // 5) / total,
        1 - no_high_at_most(n // 5) / total,
    )


@lru_cache(maxsize=None)
def _indices(size, k):
    return np.array(list(combinations(range(size), k)), dtype=np.int32)


# 오름차순 0 <= x1 < ... < x6 < 45 조합에 고유 번호 sum(C(xi, i))를 부여한다.
_CHOOSE = np.array([[comb(x, i) for x in range(45)] for i in range(1, 7)], dtype=np.int32)


def _winning_ids(game, k):
    """이 게임과 정확히 k개 일치하는 모든 추첨 결과의 고유 번호."""
    rest = np.setdiff1d(np.arange(45), game)
    inside = game[_indices(6, k)]
    outside = rest[_indices(39, 6 - k)]
    draws = np.empty((len(inside), len(outside), 6), dtype=np.int32)
    draws[:, :, :k] = inside[:, None, :]
    draws[:, :, k:] = outside[None, :, :]
    draws = draws.reshape(-1, 6)
    draws.sort(axis=1)
    return _CHOOSE[np.arange(6), draws].sum(axis=1, dtype=np.int32)


def exact_rates(games):
    """5등 이상 1건 이상, 원금 이상, 순이익 확률. 1천 원/게임, 5등 5천 원, 4등 이상 5만 원 이상."""
    n = len(games)
    if not 1 <= n < 50:
        raise ValueError("1~49게임만 지원합니다.")
    fifth = np.zeros(TOTAL, dtype=np.uint8)
    higher = np.zeros(TOTAL, dtype=bool)
    for game in games:
        if len(game) != 6 or len(set(game)) != 6 or not set(game) <= set(range(1, 46)):
            raise ValueError(f"유효하지 않은 게임 {game}")
        ticket = np.array(game, dtype=np.int32) - 1
        fifth[_winning_ids(ticket, 3)] += 1
        for k in (4, 5, 6):
            higher[_winning_ids(ticket, k)] = True

    # 보너스는 2등과 3등을 구분할 뿐 위 세 지표에는 영향을 주지 않는다.
    return tuple(np.count_nonzero(higher | (fifth >= t)) / TOTAL for t in (1, (n + 4) // 5, n // 5 + 1))


def clique_design():
    """10게임 실험안. 앞 6게임의 각 쌍에 서로 다른 공통 번호를 하나씩 배정한다."""
    games = [[] for _ in range(10)]
    numbers = iter(range(1, 46))
    for i, j in combinations(range(6), 2):
        shared = next(numbers)
        games[i].append(shared)
        games[j].append(shared)
    for game in games:
        game.extend(next(numbers) for _ in range(6 - len(game)))
    return games


def shared_three_design():
    """당첨 횟수가 한 회차에 몰리는 효과를 비교하기 위한 대조군."""
    return [[1, 2, 3, i, i + 1, i + 2] for i in range(4, 34, 3)]


def cyclic_design():
    """30게임 실험안. 45를 법으로 한 30개 방향 차가 모두 다른 블록을 평행 이동한다."""
    block = (0, 1, 3, 11, 25, 41)
    return [
        sorted((x + shift + offset) % 45 + 1 for x in block)
        for shift in (0, 3, 6) for offset in range(45) if offset % 9 in (0, 1)
    ]



@lru_cache(maxsize=2)
def design(n):
    """번호 재배치 후에도 유지되는 묶음의 구조."""
    if n not in (10, 30):
        raise ValueError("통합 설계는 10게임 또는 30게임을 지원합니다.")
    layout = np.array(clique_design() if n == 10 else cyclic_design(), dtype=int) - 1
    layout.flags.writeable = False
    return layout


@lru_cache(maxsize=2)
def design_rates(n):
    return exact_rates((design(n) + 1).tolist())
