"""시간 순서가 보장된 로컬 기록과 실제 당첨금 채점."""

from pathlib import Path

import pandas as pd


NUM_COLS = [f"num{i}" for i in range(1, 7)]


def check_history(df):
    df = df.sort_values("drwNo").reset_index(drop=True).copy()
    if df.empty or not df["drwNo"].diff().iloc[1:].eq(1).all():
        raise ValueError("비어 있거나 중복·누락된 회차가 있습니다.")
    for row in df.itertuples():
        game = list(row.nums)
        if (len(game) != 6 or pd.isna(row.bnusNo) or len(set(game + [row.bnusNo])) != 7
                or not set(game + [row.bnusNo]) <= set(range(1, 46))):
            raise ValueError(f"{row.drwNo}회 당첨번호 또는 보너스 오류")
    return df


def read_history(path="lotto_history.csv"):
    df = pd.read_csv(path)
    df["nums"] = df[NUM_COLS].values.tolist()
    return check_history(df)


def actual_prizes(path="lotto_prizes.csv"):
    """행 전체가 확인된 실제 당첨금만 반환한다."""
    if not Path(path).exists() or not Path(path).stat().st_size:
        return {}
    data = pd.read_csv(path).drop_duplicates("drwNo", keep="last")
    if "is_actual" not in data:
        return {}
    prize_cols = [f"prize{i}" for i in range(1, 6)]
    numeric = data[prize_cols].apply(pd.to_numeric, errors="coerce")
    valid = (data.is_actual.astype(str).str.lower().eq("true")
             & numeric.gt(0).all(axis=1) & numeric.mod(1).eq(0).all(axis=1))
    return {int(data.at[i, "drwNo"]): {f"{j}등": int(numeric.at[i, c]) for j, c in enumerate(prize_cols, 1)}
            for i in data.index[valid]}


def evaluate_games(
    games: list[list[int]],
    actual_set: set[int],
    bonus_num: int | None,
    prize_map: dict[str, int],
    ticket_price: int,
) -> dict:
    """보너스 번호와 회차별 실제 1~5등 당첨금을 반영해 채점합니다."""
    c1 = c2 = c3 = c4 = c5 = 0
    payout = 0
    total_matched = 0
    # 결측 배당은 등수 판정에 영향을 주지 않으며 수익 계산에서는 제외한다.
    has_prices = bool(prize_map)
    if not has_prices:
        prize_map = {f"{i}등": 0 for i in range(1, 6)}
    for g in games:
        g_set = set(g)
        hits = len(g_set & actual_set)
        total_matched += hits
        bonus_hit = (bonus_num is not None) and (bonus_num in g_set)

        if hits == 6:
            c1 += 1
            payout += prize_map["1등"]
        elif hits == 5 and bonus_hit:
            c2 += 1
            payout += prize_map["2등"]
        elif hits == 5:
            c3 += 1
            payout += prize_map["3등"]
        elif hits == 4:
            c4 += 1
            payout += prize_map["4등"]
        elif hits == 3:
            c5 += 1
            payout += prize_map["5등"]

    cost = len(games) * ticket_price
    profit = payout - cost
    roi_pct = (profit / cost) * 100.0 if cost > 0 else 0.0
    if not has_prices:
        payout = profit = roi_pct = float("nan")
    any_hit = int((c1 + c2 + c3 + c4 + c5) > 0)
    return {
        "games": len(games),
        "cost": cost,
        "payout": payout,
        "profit": profit,
        "roi_pct": roi_pct,
        "any_hit": any_hit,
        "total_matched": total_matched,
        "hit_1st": c1,
        "hit_2nd": c2,
        "hit_3rd": c3,
        "hit_4th": c4,
        "hit_5th": c5,
    }
