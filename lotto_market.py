"""공식 회차별 집계 수집. 개별 구매 내역이나 추정 당첨금은 저장하지 않는다."""

import argparse
from pathlib import Path
import time

import pandas as pd


MODE_COLS = ["auto1", "manual1", "semi1"]
COUNT_COLS = [f"winners{i}" for i in range(1, 6)]
MARKET_COLS = ["drwNo", "sales_krw", *COUNT_COLS, *MODE_COLS]


def _count(value):
    return int(str(value).replace(",", "").strip())


def parse_market(item, draw):
    """당첨번호 캐시와 대조한다. 유형별 집계가 불완전한 경우 유형만 결측 처리한다."""
    if not item:
        return None
    try:
        no = _count(item["ltEpsd"])
        numbers = sorted(_count(item[f"tm{i}WnNo"]) for i in range(1, 7))
        if (no != int(draw["drwNo"]) or numbers != list(draw["nums"])
                or _count(item["bnsWnNo"]) != int(draw["bnusNo"])
                or str(item["ltRflYmd"]) != str(draw["date"]).replace("-", "")):
            return None
        sales = _count(item["wholEpsdSumNtslAmt"])
        counts = [_count(item[f"rnk{i}WnNope"]) for i in range(1, 6)]
        if sales <= 0 or sales % 1000 or min(counts) < 0 or sum(counts) > sales // 1000:
            return None
    except (KeyError, ValueError, TypeError):
        return None
    try:
        modes = [_count(item[f"winType{i}"]) for i in range(1, 4)]
        if min(modes) < 0 or sum(modes) != counts[0]:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        modes = [None] * 3
    return dict(zip(MARKET_COLS, [no, sales, *counts, *modes]))


def read_market(path="lotto_market.csv"):
    path = Path(path)
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame(columns=MARKET_COLS).astype("Int64")
    df = pd.read_csv(path, dtype="Int64")[MARKET_COLS]
    if (df.drwNo.duplicated().any() or df[MARKET_COLS[:-3]].isna().any().any()
            or (df.sales_krw <= 0).any() or (df.sales_krw % 1000 != 0).any()
            or (df < 0).any().any() or (df[COUNT_COLS].sum(axis=1) > df.sales_krw // 1000).any()):
        raise ValueError(f"잘못된 판매·당첨 집계가 있습니다. {path}")
    missing = df[MODE_COLS].isna().any(axis=1)
    df.loc[missing | (df[MODE_COLS].sum(axis=1) != df.winners1), MODE_COLS] = pd.NA
    return df.sort_values("drwNo").reset_index(drop=True)


def _save(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.sort_values("drwNo").to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def sync_market(history, path="lotto_market.csv", limit=400, prize_path="lotto_prizes.csv"):
    """같은 세션에서 이미 조회한 번호·당첨금 응답을 재사용한다."""
    from lotto_backtest import (
        _fetch_lt645_record, _LT645_CACHE, fetch_draw_prizes, PRIZE_COLS,
    )

    if limit < 1:
        raise ValueError("수집 회차 수는 양수여야 합니다.")
    from lotto_scoring import actual_prizes

    path = Path(path)
    market = read_market(path)
    cached = set(market.drwNo)
    targets = history.sort_values("drwNo").tail(limit)
    known = set(actual_prizes(prize_path))
    pending = targets[~targets.drwNo.isin(cached & known)].iloc[::-1]
    if pending.empty:
        return market
    print(f"[판매 집계] {len(pending)}회 수집 예정")
    prize_path = Path(prize_path)
    prizes = (pd.read_csv(prize_path) if prize_path.exists() and prize_path.stat().st_size
              else pd.DataFrame(columns=PRIZE_COLS))
    if "is_actual" not in prizes:
        prizes["is_actual"] = False
    rows, amounts = [], []
    failures = 0
    for draw in pending.to_dict("records"):
        no = int(draw["drwNo"])
        if no not in _LT645_CACHE:
            time.sleep(0.15)
        item = _fetch_lt645_record(no)
        row = parse_market(item, draw)
        if row is None:
            failures += 1
            print(f"[집계 제외] {no}회 미응답 또는 필드 불일치")
            if failures >= 3:
                break
            continue
        failures = 0
        rows.append(row)
        if no not in known:
            values, actual = fetch_draw_prizes(no)
            if actual:
                amounts.append([no, *[values[f"{k}등"] for k in range(1, 6)], True])
        if len(rows) % 50 == 0:
            print(f"[판매 집계] {len(rows)}회 확인")
    if amounts:
        new = pd.DataFrame(amounts, columns=PRIZE_COLS)
        combined = pd.concat([prizes[PRIZE_COLS], new], ignore_index=True) if len(prizes) else new
        _save(combined.drop_duplicates("drwNo", keep="last"), prize_path)
    if rows:
        new = pd.DataFrame(rows, columns=MARKET_COLS).astype("Int64")
        market = (pd.concat([market, new], ignore_index=True).drop_duplicates("drwNo", keep="last")
                  .sort_values("drwNo").reset_index(drop=True))
        _save(market, path)
    print(f"[판매 집계] 확인 {len(rows)}/{len(pending)}회, 누적 {len(market)}회, 실제 당첨금 추가 {len(amounts)}회")
    return market


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=400)
    args = parser.parse_args()
    history = pd.read_csv("lotto_history.csv")
    history["nums"] = history[[f"num{i}" for i in range(1, 7)]].values.tolist()
    sync_market(history, limit=args.draws)
