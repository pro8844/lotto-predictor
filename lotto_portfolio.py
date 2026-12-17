"""판매량을 반영한 수동 1등 밀집도 추정과 조합 구조를 보존하는 번호 재배치."""

from dataclasses import dataclass

import numpy as np

from lotto_design import design


MIN_TRAIN = 80
MIN_VALIDATION = 60
N_CANDIDATES = 16
FEATURES = ("생일 범위 개수", "연번 쌍", "번호 폭", "홀짝 불균형", "끝수 쌍", "용지 인접 쌍", "AC")
I, J = np.triu_indices(6, 1)


def combo_features(games):
    """당첨번호와 후보 조합에 동일하게 적용할 사전 관측 가능 특성."""
    x = np.sort(np.asarray(games, dtype=int).reshape(-1, 6), axis=1)
    delta = x[:, J] - x[:, I]
    row, col = (x - 1) // 7, (x - 1) % 7
    neighbours = (abs(row[:, J] - row[:, I]) <= 1) & (abs(col[:, J] - col[:, I]) <= 1)
    return np.column_stack([
        (x <= 31).sum(1), (delta == 1).sum(1), x[:, -1] - x[:, 0],
        abs((x % 2).sum(1) - 3), (delta % 10 == 0).sum(1), neighbours.sum(1),
        1 + (np.diff(np.sort(delta, axis=1), axis=1) != 0).sum(1) - 5,
    ]).astype(float)


def block_interval(values, block=10, repeats=2000):
    """동일 회차의 짝지은 차이를 원형 이동 블록으로 재표집한다."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(42)
    width = (len(values) + block - 1) // block
    starts = rng.integers(len(values), size=(repeats, width, 1))
    idx = (starts + np.arange(block)).reshape(repeats, -1)[:, :len(values)] % len(values)
    return tuple(np.quantile(values[idx].mean(1), [0.025, 0.975]).tolist())


def _ridge(x, y):
    """표준화한 특성에 고정 강도 L2 규제를 적용한 뒤 원 단위 계수로 복원한다."""
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    beta = np.linalg.solve(z.T @ z + 30 * np.eye(x.shape[1]), z.T @ (y - y.mean())) / scale
    return beta, float(y.mean() - mean @ beta)


@dataclass(frozen=True)
class BehaviorFit:
    samples: int
    validation: int
    mse: float
    baseline_mse: float
    interval: tuple[float, float]
    beta: np.ndarray | None = None
    intercept: float = 0.0

    @property
    def enabled(self):
        return self.beta is not None and self.validation >= MIN_VALIDATION and self.interval[1] < 0

    @property
    def status(self):
        if self.validation < MIN_VALIDATION:
            return "검증 표본 부족 · 균등 배치"
        if not self.enabled:
            return "개선 근거 부족 · 균등 배치"
        return "수동 당첨 쏠림 추정 반영"


class BuyerHistory:
    """각 회차의 모델과 검증 오차는 그 회차가 오기 전에 알 수 있던 값만 사용한다."""

    def __init__(self, history, market):
        data = (history[["drwNo", "nums"]].merge(market, on="drwNo", validate="one_to_one")
                .dropna(subset=["manual1", "sales_krw"]).sort_values("drwNo"))
        self.data = data
        self.nos = data.drwNo.to_numpy(dtype=int)
        self.x = combo_features(data.nums.tolist())
        # 1억 게임당 수동으로 선택된 1등 게임 수. 분모는 모든 방식의 총판매 게임 수.
        self.y = np.log1p(data.manual1.to_numpy(float) * 1e11 / data.sales_krw.to_numpy(float))
        self.errors = []
        for t in range(MIN_TRAIN, len(data)):
            beta, intercept = _ridge(self.x[:t], self.y[:t])
            predicted = self.x[t] @ beta + intercept
            self.errors.append(((predicted - self.y[t]) ** 2, (self.y[:t].mean() - self.y[t]) ** 2))

    def before(self, target):
        n = int(np.searchsorted(self.nos, target))
        val = max(0, n - MIN_TRAIN)
        nan = float("nan")
        if not val:
            return BehaviorFit(n, 0, nan, nan, (nan, nan))
        losses = np.array(self.errors[:val])
        interval = block_interval(losses[:, 0] - losses[:, 1])
        beta, intercept = _ridge(self.x[:n], self.y[:n])
        return BehaviorFit(n, val, *losses.mean(0), interval, beta, intercept)


def portfolio(target, n_games, fit=None, seed=0):
    """후보 전체에 하나의 치환을 적용한다. 기준 배치는 항상 첫 후보와 같다."""
    layout = design(n_games)
    rng = np.random.default_rng([int(target), int(seed), 645])
    m = N_CANDIDATES if fit is not None and fit.enabled else 1
    labels = np.array([rng.permutation(45) + 1 for _ in range(m)])
    candidates = np.sort(labels[:, layout], axis=2)
    choice = 0
    if m > 1:
        scores = (combo_features(candidates) @ fit.beta + fit.intercept).reshape(m, n_games)
        # 극단적인 외삽의 영향을 줄이고, 평균 외에 게임별 상위 꼬리도 억제한다.
        scores = np.maximum(scores, 0)
        choice = int(np.argmin(scores.mean(1) + 0.25 * scores.max(1)))
    return candidates[choice].tolist()
