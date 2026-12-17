"""같은 회차와 예산으로 균등 무작위, 조합 설계, 수동 쏠림 반영 정책을 비교한다."""

from pathlib import Path

import numpy as np
import pandas as pd

from lotto_design import design_rates, random_rates
from lotto_portfolio import BuyerHistory, block_interval, portfolio
from lotto_scoring import check_history, evaluate_games


METHODS = ("무작위", "균등 설계", "통합 정책")
METRICS = ("hit", "recover", "profit", "roi")
LABELS = ("당첨", "원금 이상", "순이익", "수익률")


def _random_games(rng, size):
    games = set()
    while len(games) < size:
        games.add(tuple(sorted(rng.choice(45, 6, replace=False) + 1)))
    return list(games)


def run_portfolio_backtest(history, market, prizes, draws=200, seeds=30, sizes=(10, 30)):
    history = check_history(history)
    if not 1 <= draws <= len(history) or seeds < 1:
        raise ValueError("회차 수는 이력 범위 안에 있어야 하며 시드 수는 양수여야 합니다.")
    if not sizes or not set(sizes) <= {10, 30} or len(set(sizes)) != len(sizes):
        raise ValueError("10게임 또는 30게임을 선택하세요.")
    panel = BuyerHistory(history, market)
    records = []
    for row in history.tail(draws).itertuples():
        no = int(row.drwNo)
        fit = panel.before(no)
        winning = set(row.nums)
        price = prizes.get(no)
        for size in sizes:
            for seed in range(seeds):
                rng = np.random.default_rng([no, seed, size, 0])
                plain = portfolio(no, size, seed=seed)
                games = (_random_games(rng, size), plain,
                         portfolio(no, size, fit, seed) if fit.enabled else plain)
                for method, tickets in zip(METHODS, games):
                    # 배당 누락 시 당첨 여부와 등수만 채점한다. 금액 지표는 결측으로 둔다.
                    scored = evaluate_games(tickets, winning, int(row.bnusNo), price, 1000)
                    records.append({
                        "drwNo": no, "seed": seed, "games": size, "method": method,
                        "enabled": fit.enabled, "training_rows": fit.samples,
                        "hit": scored["any_hit"], "recover": scored["profit"] >= 0 if price else np.nan,
                        "profit": scored["profit"] > 0 if price else np.nan, "roi": scored["roi_pct"] / 100,
                        **{k: v for k, v in scored.items() if k.startswith("hit_")},
                    })
    return pd.DataFrame(records), panel


def summarize(records):
    """먼저 시드를 평균하고 회차 단위 짝을 유지한 채 차이의 95% 구간을 구한다."""
    by_draw = (records.groupby(["games", "drwNo", "method"], sort=False)[list(METRICS)]
               .mean().reset_index().sort_values("drwNo"))
    summary = []
    for size, subset in by_draw.groupby("games"):
        baseline = subset[subset.method == METHODS[0]].set_index("drwNo")
        for method in METHODS:
            rows = subset[subset.method == method].set_index("drwNo")
            expected = random_rates(size) if method == METHODS[0] else design_rates(size)
            for j, key in enumerate(METRICS):
                delta = (rows[key] - baseline[key]).dropna()
                # 기간에 구멍이 있으면 연속 블록을 인위적으로 이어 붙이지 않는다.
                continuous = np.all(np.diff(delta.index) == 1)
                ci = block_interval(delta.values * 100) if continuous else (np.nan, np.nan)
                summary.append({
                    "games": size, "method": method, "metric": key, "draws": len(delta),
                    "exact_pct": 100 * expected[j] if j < 3 else np.nan,
                    "observed_pct": 100 * rows[key].mean(), "vs_random_pp": 100 * delta.mean(),
                    "low_pp": ci[0], "high_pp": ci[1],
                })
    return pd.DataFrame(summary), by_draw


def behavior_summary(panel):
    """실제 1등 게임 유형과 구매 쏠림 대용 지표의 기술통계."""
    data = panel.data
    if data.empty:
        return pd.DataFrame()
    numbers = np.asarray(data.nums.tolist())
    masks = {
        "전체": np.ones(len(data), dtype=bool),
        "1~31 다섯 개 이상": (numbers <= 31).sum(1) >= 5,
        "1~31 네 개 이하": (numbers <= 31).sum(1) < 5,
        "연번 포함": (np.diff(np.sort(numbers), axis=1) == 1).any(1),
        "연번 없음": (np.diff(np.sort(numbers), axis=1) != 1).all(1),
    }
    results = []
    for label, mask in masks.items():
        sub = data[mask]
        if sub.empty:
            continue
        unit = sub.sales_krw.sum() / 1e11
        results.append({"구분": label, "회차": len(sub),
                        "자동": int(sub.auto1.sum()), "수동": int(sub.manual1.sum()),
                        "반자동": int(sub.semi1.sum()), "자동/1억게임": sub.auto1.sum() / unit,
                        "수동/1억게임": sub.manual1.sum() / unit})
    return pd.DataFrame(results)


def _percent(x):
    return "—" if pd.isna(x) else f"{x:.3f}%"


def write_report(records, panel, output_dir="charts"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary, by_draw = summarize(records)
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    by_draw.to_csv(output / "draw_metrics.csv", index=False, encoding="utf-8-sig")
    counts = records.drop_duplicates("drwNo")
    counts[["drwNo", "training_rows", "enabled"]].to_csv(output / "behavior_gate.csv", index=False)
    last = int(counts.drwNo.max())
    fit = panel.before(last + 1)
    behavior = behavior_summary(panel)
    lines = [
        "# 로또 6/45 통합 검증", "",
        f"{counts.drwNo.min()}~{last}회 · {len(counts)}회 · 시드 {records.seed.nunique()}개 · "
        f"실제 당첨금 {counts.roi.count()}회 · 수동 쏠림 모형 적용 {counts.enabled.sum()}회", "",
        "## 동일 예산에서의 이론 확률", "",
        "|게임|방법|한 번 이상 당첨|원금 이상|순이익|",
        "|---:|---|---:|---:|---:|",
    ]
    for size in sorted(records.games.unique()):
        for name, rates in (("무작위 평균", random_rates(size)), ("통합 설계", design_rates(size))):
            lines.append(f"|{size}|{name}|" + "|".join(_percent(p * 100) for p in rates) + "|")
    lines.extend([
        "", "공정한 추첨, 게임당 1천 원, 5등 5천 원, 4등 이상 5만 원 이상으로 계산했다. "
        "동일한 번호 치환은 조합의 중복 구조와 이론 확률을 유지한다. 같은 수의 서로 다른 조합은 1등 확률이 같다.",
        "", "## 과거 회차 재현", "",
        "|게임|방법|지표|회차|관측값|무작위 대비 차이(%p)|차이의 95% 구간(%p)|",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    for r in summary.itertuples():
        interval = "—" if pd.isna(r.low_pp) else f"{r.low_pp:+.3f} ~ {r.high_pp:+.3f}"
        diff = "—" if pd.isna(r.vs_random_pp) else f"{r.vs_random_pp:+.3f}"
        if r.method == METHODS[0]:
            diff = interval = "—"
        lines.append(f"|{r.games}|{r.method}|{LABELS[METRICS.index(r.metric)]}|{r.draws}|"
                     f"{_percent(r.observed_pct)}|{diff}|{interval}|")
    lines.extend([
        "", "동일 회차에서 시드별 결과를 먼저 평균했다. 차이의 구간은 연속 10회 원형 블록을 2,000회 "
        "재표집한 탐색적 백분위 구간이다. 20회 미만이거나 평가 회차에 공백이 있으면 구간을 표시하지 않는다. "
        "순이익은 총당첨금이 구매액을 초과한 경우다. 금액 지표는 실제 지급액이 확인된 회차에 한하며 "
        "가상 추가 당첨으로 인한 배당 변동이나 세금은 반영하지 않는다.",
        "", "## 구매 방식별 1등 게임", "",
        f"유효한 집계 {fit.samples}회 · 순차 검증 {fit.validation}회 · 다음 회차 {fit.status}", "",
    ])
    if fit.validation:
        lines.append(f"판매량 보정 수동 1등 지표의 평균제곱오차는 회귀 {fit.mse:.5f}, "
                     f"과거 평균 {fit.baseline_mse:.5f}이다.")
        if np.isfinite(fit.interval[0]):
            lines.append(f"오차 차이의 95% 구간은 [{fit.interval[0]:+.5f}, {fit.interval[1]:+.5f}]이다.")
    if not behavior.empty:
        lines.extend(["", "|" + "|".join(behavior.columns) + "|", "|---|---:|---:|---:|---:|---:|---:|"])
        for values in behavior.round(3).itertuples(index=False, name=None):
            lines.append("|" + "|".join(map(str, values)) + "|")
    lines.extend(["", "분모는 자동·수동·반자동 전체 판매 게임 수다. 당첨 게임의 유형별 집계만 관측되므로 "
                  "개별 구매자 수나 전체 수동 구매 비율은 알 수 없다. 집단별 차이는 기술통계로 해석한다."])
    report = "\n".join(lines) + "\n"
    (output / "validation.md").write_text(report, encoding="utf-8")
    print(report)
    return summary


def plot_intervals(summary, records, panel, output_dir):
    """예산별 관측치와 짝지은 차이의 구간을 한 화면에서 읽도록 구성한다."""
    import matplotlib.pyplot as plt

    rows = summary[summary.method == METHODS[2]].reset_index(drop=True)
    base = summary[summary.method == METHODS[0]].reset_index(drop=True)
    n = len(rows)
    last = records.drwNo.max()
    fit = panel.before(last + 1)
    ink, muted, accent = "#102e46", "#50667a", "#007c72"
    fig = plt.figure(figsize=(12.8, 4.25 + n * 0.50), facecolor="white")
    fig.text(.055, .914, "같은 게임 수에서 무작위와 얼마나 달랐나", fontsize=21, weight="bold", color=ink)
    fig.text(.055, .858, f"{records.drwNo.min()}~{last}회  ·  {records.drwNo.nunique()}개 추첨  ·  "
             f"시드 {records.seed.nunique()}개  ·  실제 당첨금 {records.drop_duplicates('drwNo').roi.count()}회",
             color=muted, fontsize=11)
    top, bottom = .735, .25
    ax = fig.add_axes([.535, bottom, .27, top - bottom])
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.axvline(0, color=muted, lw=1, ls="--")
    ax.tick_params(axis="x", labelcolor=muted, length=0, pad=6, labelsize=9)
    ax.grid(axis="x", color="#e1e9ef", lw=.7)
    ax.margins(x=.12)
    for x, title, align in ((.055, "예산", "left"), (.15, "지표", "left"), (.337, "무작위", "right"),
                            (.442, "통합", "right"), (.67, "무작위 대비 95% 구간 (%p)", "center"),
                            (.95, "차이 (%p)", "right")):
        fig.text(x, top + .03, title, color=muted, fontsize=11, weight="bold", ha=align)
    for i, row in rows.iterrows():
        y = top - (i + .5) * (top - bottom) / n
        color = accent if row.low_pp > 0 else "#b6432d" if row.high_pp < 0 else muted
        if i % 4 == 0:
            fig.text(.055, y, f"{row.games}게임", va="center", fontsize=12, weight="bold", color=ink)
            yline = y + (top - bottom) / n / 2
            fig.add_artist(plt.Line2D([.055, .95], [yline, yline], transform=fig.transFigure,
                                      color="#dae3eb", lw=1))
        fig.text(.15, y, LABELS[METRICS.index(row.metric)], va="center", fontsize=11, color=ink)
        for pos, val in ((.337, base.iloc[i].observed_pct), (.442, row.observed_pct)):
            fig.text(pos, y, "—" if pd.isna(val) else f"{val:.2f}%", ha="right", va="center",
                     fontsize=11, color=ink)
        if pd.notna(row.low_pp):
            ax.plot([row.low_pp, row.high_pp], [i, i], color=color, lw=2.2, solid_capstyle="round")
        if pd.notna(row.vs_random_pp):
            ax.scatter(row.vs_random_pp, i, color=color, s=50, zorder=3, edgecolor="white")
            fig.text(.95, y, f"{row.vs_random_pp:+.2f}", ha="right", va="center",
                     fontsize=12, color=color, weight="bold")
    fig.text(.055, .135, "점은 관측 차이, 선은 10회 블록 부트스트랩 95% 구간입니다. "
             "구간이 0을 지나면 차이의 방향을 확정하기 어렵습니다.", color=muted, fontsize=10)
    fig.text(.055, .073, f"다음 회차   |   수동 1등 집계 {fit.samples}회   ·   순차 검증 {fit.validation}회"
             f"   ·   {fit.status}", fontsize=11, color=ink, weight="bold")
    fig.savefig(Path(output_dir) / "validation.png", dpi=140)
    plt.close(fig)


def chart_tables(records):
    """기존 차트 인터페이스에 맞춰 실제 금액이 있는 회차의 시드별 수익률을 준비한다."""
    frame = records.copy()
    frame["전략"] = frame.games.astype(str) + "게임 " + frame.method
    seed_rows = frame.groupby(["seed", "전략"], sort=False)
    roi = (100 * seed_rows.roi.mean()).unstack("전략").reindex(columns=frame["전략"].unique())
    hits = ["hit_1st", "hit_2nd", "hit_3rd", "hit_4th", "hit_5th"]
    stats = seed_rows[hits].sum().groupby("전략", sort=False).mean()
    stats.columns = [f"평균_{i}등" for i in range(1, 6)]
    stats["평균_수익률"] = roi.mean()
    stats["수익률_표준편차"] = roi.std(ddof=0)
    return stats.reset_index(), roi
