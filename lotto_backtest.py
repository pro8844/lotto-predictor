from pathlib import Path
import os
from datetime import datetime
import time
import requests
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from lotto_scoring import NUM_COLS, evaluate_games
from lotto_algorithms import (
    build_anti_popularity_context,
    fit_dirichlet_ising_params,
    prepare_dpp_number_kernel,
    recommend_anti_popularity_ev,
    recommend_covering_anti_pop,
    recommend_covering_dirichlet,
    recommend_covering_uniform,
    recommend_dirichlet_ising_mcmc,
    recommend_k_dpp,
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": "https://www.dhlottery.co.kr/lt645/result",
}
LT645_API_URL = "https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do"
_LT645_SESSION = requests.Session()
_LT645_SESSION.headers.update(HEADERS)
_LT645_CACHE: dict[int, dict] = {}

CSV_COLS = ["drwNo", "date", *NUM_COLS, "bnusNo"]
PRIZE_COLS = ["drwNo", "prize1", "prize2", "prize3", "prize4", "prize5", "is_actual"]

FALLBACK_PRIZE_MAP = {
    "1등": 2_000_000_000,
    "2등": 55_000_000,
    "3등": 1_400_000,
    "4등": 50_000,
    "5등": 5_000,
}

# (전략명, 실행 모드, 난수 시드 오프셋)
BASELINE_NAME = "완전 무작위 기준선"
STRATEGIES = [
    ("ML + 통계 필터", "ml_filter", 0),
    ("순수 ML 확률 (필터 없음)", "ml_only", 100_000),
    ("순수 통계 필터 (균등 확률)", "filter_only", 200_000),
    (BASELINE_NAME, "random", 300_000),
    ("1. 파리뮤추얼 EV (Anti-Pop)", "anti_pop", 400_000),
    ("2. 커버링 휠링 (균등)", "covering", 500_000),
    ("2-A. 커버링 + Dirichlet 축소", "covering_dirichlet", 550_000),
    ("2-B. 커버링 + Anti-Pop 하이브리드", "covering_anti_pop", 580_000),
    ("3. 2단계 k-DPP", "k_dpp", 600_000),
    ("4. Dirichlet-Ising MCMC", "dirichlet_ising", 700_000),
]


def _fetch_lt645_record(drw_no: int | None = None) -> dict | None:
    """동행복권 신규 JSON API(selectPstLt645Info.do)에서 회차 정보(번호+당첨금)를 조회합니다."""
    drw_key = int(drw_no) if drw_no is not None else None
    if drw_key is not None and drw_key in _LT645_CACHE:
        return _LT645_CACHE[drw_key]

    params = {"srchLtEpsd": drw_key} if drw_key is not None else None
    try:
        res = _LT645_SESSION.get(LT645_API_URL, params=params, timeout=10)
        res.raise_for_status()
        payload = res.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        items = data.get("list") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            return None
        item = items[0]
        if not isinstance(item, dict):
            return None
        epsd = int(item.get("ltEpsd"))
        if epsd < 1 or (drw_key is not None and epsd != drw_key):
            return None
        numbers = [int(item.get(f"tm{i}WnNo")) for i in range(1, 7)]
        numbers.append(int(item.get("bnsWnNo")))
        if len(set(numbers)) != 7 or min(numbers) < 1 or max(numbers) > 45:
            return None
        _format_ymd(item.get("ltRflYmd"))
        _LT645_CACHE[epsd] = item
        return item
    except (requests.RequestException, ValueError, TypeError) as exc:
        label = f"{drw_key}회차" if drw_key is not None else "최신 회차"
        print(f"[경고] {label} 신규 API 조회 실패: {exc}")
        return None


def _format_ymd(ymd: str) -> str:
    value = str(ymd)
    if len(value) != 8 or not value.isdecimal():
        raise ValueError("잘못된 추첨일")
    return datetime.strptime(value, "%Y%m%d").date().isoformat()


def get_latest_draw_no(fallback_from: int | None = None) -> int | None:
    """동행복권 신규 JSON API에서 최신 회차 번호를 조회합니다."""
    item = _fetch_lt645_record(None)
    if item and item.get("ltEpsd") is not None:
        return int(item["ltEpsd"])

    if fallback_from is not None:
        probe = int(fallback_from) + 1
        last_valid = int(fallback_from)
        while True:
            was_cached = probe in _LT645_CACHE
            rec = _fetch_lt645_record(probe)
            if rec and rec.get("ltEpsd") is not None and int(rec["ltEpsd"]) == probe:
                last_valid = probe
                probe += 1
                if not was_cached:
                    time.sleep(0.03)
            else:
                break
        return last_valid

    return None


def fetch_draws_by_list(drw_list: list[int], sleep_sec: float = 0.03) -> pd.DataFrame:
    """요청된 회차 목록(당첨 번호 6개 + 보너스 번호)을 동행복권 신규 JSON API에서 수집합니다."""
    rows = []
    for drw in drw_list:
        drw_key = int(drw)
        was_cached = drw_key in _LT645_CACHE
        item = _fetch_lt645_record(drw_key)
        if (
            item
            and all(item.get(f"tm{i}WnNo") is not None for i in range(1, 7))
            and item.get("bnsWnNo") is not None
        ):
            try:
                nums = sorted(int(item[f"tm{i}WnNo"]) for i in range(1, 7))
                row = {
                    "drwNo": int(item.get("ltEpsd", drw_key)),
                    "date": _format_ymd(item.get("ltRflYmd", "")),
                }
                for idx, val in enumerate(nums, start=1):
                    row[f"num{idx}"] = val
                row["bnusNo"] = int(item["bnsWnNo"])
                rows.append(row)
            except (ValueError, TypeError) as exc:
                print(f"[경고] {drw_key}회차 당첨번호 파싱 실패: {exc}")
        if not was_cached and sleep_sec > 0:
            time.sleep(sleep_sec)

    if not rows:
        return pd.DataFrame(columns=CSV_COLS)
    return pd.DataFrame(rows, columns=CSV_COLS).sort_values("drwNo").reset_index(drop=True)


def load_or_update_lotto_csv(
    csv_path: str = "lotto_history.csv",
    start_drw: int | None = None,
    initial_window: int = 240,
) -> pd.DataFrame:
    """로컬 CSV 캐시를 읽고 신규 회차 또는 bnusNo가 누락된 회차만 증분 수집합니다."""
    path = Path(csv_path)

    if path.exists() and path.stat().st_size > 0:
        cached_df = pd.read_csv(path)
        cached_df["drwNo"] = cached_df["drwNo"].astype(int)
        if "bnusNo" not in cached_df.columns:
            cached_df["bnusNo"] = pd.NA
        cached_df["bnusNo"] = pd.to_numeric(cached_df["bnusNo"], errors="coerce").astype("Int64")
        cached_df = (
            cached_df[CSV_COLS]
            .drop_duplicates(subset=["drwNo"], keep="last")
            .sort_values("drwNo")
            .reset_index(drop=True)
        )
        valid_drws = set(cached_df.loc[cached_df["bnusNo"].notna(), "drwNo"].tolist())
        max_cached = int(cached_df["drwNo"].max())
    else:
        cached_df = pd.DataFrame(columns=CSV_COLS)
        cached_df["bnusNo"] = cached_df["bnusNo"].astype("Int64")
        valid_drws = set()
        max_cached = None

    latest_drw = get_latest_draw_no(fallback_from=max_cached)
    if latest_drw is None:
        if not cached_df.empty:
            print(f"[경고] 최신 회차 조회 불가. 로컬 캐시({len(cached_df)}개 회차)를 그대로 사용합니다.")
            cached_df["nums"] = cached_df[NUM_COLS].astype(int).values.tolist()
            return cached_df
        raise RuntimeError("최신 회차 번호를 가져올 수 없고 로컬 캐시 파일도 존재하지 않습니다.")

    if start_drw is not None:
        target_start = max(1, start_drw)
    elif not cached_df.empty:
        target_start = int(cached_df["drwNo"].min())
    else:
        target_start = max(1, latest_drw - initial_window + 1)

    missing_drws = [d for d in range(target_start, latest_drw + 1) if d not in valid_drws]

    if missing_drws:
        print(
            f"[당첨번호 캐시 갱신] {len(missing_drws)}건 수집 시작 "
            f"({min(missing_drws)}회 ~ {max(missing_drws)}회)..."
        )
        new_df = fetch_draws_by_list(missing_drws)
        if not new_df.empty:
            new_df["bnusNo"] = pd.to_numeric(new_df["bnusNo"], errors="coerce").astype("Int64")
            combined = new_df.copy() if cached_df.empty else pd.concat([cached_df, new_df], ignore_index=True)
            combined = (
                combined[CSV_COLS]
                .drop_duplicates(subset=["drwNo"], keep="last")
                .sort_values("drwNo")
                .reset_index(drop=True)
            )
            combined["bnusNo"] = combined["bnusNo"].astype("Int64")
            combined.to_csv(path, index=False, encoding="utf-8-sig")
            cached_df = combined
            print(f"[당첨번호 캐시 저장] {path.resolve()} (총 {len(cached_df)}개 회차)")
    else:
        print(f"[당첨번호 캐시 적중] 최신 {latest_drw}회차까지 저장되어 있습니다.")

    cached_df["nums"] = cached_df[NUM_COLS].astype(int).values.tolist()
    return cached_df


def fetch_draw_prizes(drw_no: int) -> tuple[dict[str, int], bool]:
    """동행복권 신규 JSON API에서 실제 1~5등 '1게임당 당첨금액'을 조회합니다."""
    item = _fetch_lt645_record(drw_no)
    parsed: dict[str, int] = {}

    if item:
        for rank_idx in range(1, 6):
            raw_amt = item.get(f"rnk{rank_idx}WnAmt")
            if raw_amt is not None:
                try:
                    cleaned = raw_amt.replace(",", "").strip() if isinstance(raw_amt, str) else raw_amt
                    amt = int(cleaned)
                except (ValueError, TypeError):
                    continue
                if amt > 0:
                    parsed[f"{rank_idx}등"] = amt

    if all(rank in parsed for rank in FALLBACK_PRIZE_MAP):
        return parsed, True

    merged = {**FALLBACK_PRIZE_MAP, **parsed}
    return merged, False


def load_or_update_prizes_csv(
    drw_list: list[int],
    csv_path: str = "lotto_prizes.csv",
    sleep_sec: float = 0.08,
    retry_fallback: bool = True,
) -> dict[int, dict[str, int]]:
    """평가 회차 목록의 실제 1~5등 당첨금을 lotto_prizes.csv에 캐싱하고 반환합니다."""
    path = Path(csv_path)
    target_drws = sorted(set(int(d) for d in drw_list))

    if path.exists() and path.stat().st_size > 0:
        cached_df = pd.read_csv(path)
        cached_df["drwNo"] = cached_df["drwNo"].astype(int)
        if "is_actual" not in cached_df:
            cached_df["is_actual"] = False
        cached_df["is_actual"] = cached_df["is_actual"].astype(str).str.lower().eq("true")
        for i in range(1, 6):
            values = pd.to_numeric(cached_df[f"prize{i}"], errors="coerce")
            valid = values.gt(0) & values.mod(1).eq(0)
            cached_df["is_actual"] &= valid
            cached_df[f"prize{i}"] = values.where(valid, FALLBACK_PRIZE_MAP[f"{i}등"]).astype("int64")
        cached_df = (
            cached_df[PRIZE_COLS]
            .drop_duplicates(subset=["drwNo"], keep="last")
            .sort_values("drwNo")
            .reset_index(drop=True)
        )
    else:
        cached_df = pd.DataFrame(columns=PRIZE_COLS)

    if cached_df.empty:
        valid_drws = set()
    elif retry_fallback:
        valid_drws = set(cached_df.loc[cached_df["is_actual"], "drwNo"].tolist())
    else:
        valid_drws = set(cached_df["drwNo"].tolist())

    missing_drws = [d for d in target_drws if d not in valid_drws]

    if missing_drws:
        print(
            f"[당첨금 캐시 갱신] 평가 회차 실제 당첨금 {len(missing_drws)}건 수집 시작 "
            f"({min(missing_drws)}회 ~ {max(missing_drws)}회)..."
        )
        new_rows = []
        actual_ok = 0
        for drw in missing_drws:
            was_cached = int(drw) in _LT645_CACHE
            prize_map, is_actual = fetch_draw_prizes(drw)
            if is_actual:
                actual_ok += 1
            new_rows.append({
                "drwNo": drw,
                "prize1": prize_map["1등"],
                "prize2": prize_map["2등"],
                "prize3": prize_map["3등"],
                "prize4": prize_map["4등"],
                "prize5": prize_map["5등"],
                "is_actual": is_actual,
            })
            if not was_cached and sleep_sec > 0:
                time.sleep(sleep_sec)

        new_df = pd.DataFrame(new_rows, columns=PRIZE_COLS)
        combined = new_df if cached_df.empty else pd.concat([cached_df, new_df], ignore_index=True)
        combined = (
            combined[PRIZE_COLS]
            .drop_duplicates(subset=["drwNo"], keep="last")
            .sort_values("drwNo")
            .reset_index(drop=True)
        )
        combined.to_csv(path, index=False, encoding="utf-8-sig")
        cached_df = combined
        print(f"[당첨금 캐시 저장] {path.resolve()} (실제 파싱 성공 {actual_ok}/{len(missing_drws)}건)")
    else:
        print(f"[당첨금 캐시 적중] 평가 대상 {len(target_drws)}개 회차의 실제 당첨금이 캐싱되어 있습니다.")

    prize_lookup: dict[int, dict[str, int]] = {}
    indexed = cached_df.set_index("drwNo")
    for drw in target_drws:
        if drw in indexed.index:
            row = indexed.loc[drw]
            prize_lookup[drw] = {
                "1등": int(row["prize1"]),
                "2등": int(row["prize2"]),
                "3등": int(row["prize3"]),
                "4등": int(row["prize4"]),
                "5등": int(row["prize5"]),
            }
        else:
            prize_lookup[drw] = dict(FALLBACK_PRIZE_MAP)

    return prize_lookup


def extract_features_for_target(history_draws: list[list[int]], target_drw_no: int, lookback: int = 20) -> pd.DataFrame:
    recent_slice = history_draws[-lookback:]
    prev_nums = set(history_draws[-1])
    prev_sum = sum(history_draws[-1])
    prev_odd = sum(1 for x in history_draws[-1] if x % 2 == 1)
    prev_low = sum(1 for x in history_draws[-1] if x <= 22)

    total_counts = {n: 0 for n in range(1, 46)}
    for draw in history_draws:
        for x in draw:
            total_counts[x] += 1

    rows = []
    for n in range(1, 46):
        w5 = sum(1 for draw in history_draws[-5:] if n in draw)
        w10 = sum(1 for draw in history_draws[-10:] if n in draw)
        w20 = sum(1 for draw in recent_slice if n in draw)

        gap = lookback
        for idx, draw in enumerate(reversed(history_draws), start=1):
            if n in draw:
                gap = idx
                break

        rows.append({
            "drwNo": target_drw_no,
            "num": n,
            "is_odd": int(n % 2 == 1),
            "is_low": int(n <= 22),
            "cum_rate": total_counts[n] / len(history_draws),
            "freq_5": w5 / 5.0,
            "freq_10": w10 / 10.0,
            "freq_20": w20 / len(recent_slice),
            "gap": gap,
            "in_prev_draw": int(n in prev_nums),
            "prev_sum": prev_sum,
            "prev_odd": prev_odd,
            "prev_low": prev_low,
        })
    return pd.DataFrame(rows)


def build_training_table(df_draws: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    frames = []
    all_nums_list = df_draws["nums"].tolist()
    for t in range(lookback, len(df_draws)):
        drw_no = int(df_draws.iloc[t]["drwNo"])
        target_set = set(df_draws.iloc[t]["nums"])
        feat = extract_features_for_target(all_nums_list[:t], drw_no, lookback=lookback)
        feat["target"] = feat["num"].map(lambda x: int(x in target_set))
        frames.append(feat)
    return pd.concat(frames, ignore_index=True)


def precompute_rolling_probabilities(
    df_draws: pd.DataFrame,
    window_size: int = 150,
    test_draws: int = 50,
    lookback: int = 20,
    model_seed: int = 42,
) -> tuple[list[int], dict[int, dict[int, float]]]:
    feature_cols = [
        "num", "is_odd", "is_low", "cum_rate",
        "freq_5", "freq_10", "freq_20", "gap",
        "in_prev_draw", "prev_sum", "prev_odd", "prev_low",
    ]

    if df_draws["drwNo"].duplicated().any():
        raise ValueError("중복 회차가 있습니다.")
    df_draws = df_draws.sort_values("drwNo").reset_index(drop=True)
    full_feat_df = build_training_table(df_draws, lookback=lookback)
    available_drws = sorted(full_feat_df["drwNo"].unique())

    if len(available_drws) <= test_draws:
        raise ValueError("데이터 길이가 test_draws보다 짧습니다. 수집 회차 수를 늘려주세요.")

    eval_drws = available_drws[-test_draws:]
    prob_by_drw: dict[int, dict[int, float]] = {}

    for target_drw in eval_drws:
        prior_drws = [d for d in available_drws if d < target_drw][-window_size:]
        train_slice = full_feat_df[full_feat_df["drwNo"].isin(prior_drws)]
        test_slice = full_feat_df[full_feat_df["drwNo"] == target_drw].copy()

        model = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            random_state=model_seed,
        )
        model.fit(train_slice[feature_cols], train_slice["target"])
        preds = model.predict_proba(test_slice[feature_cols])[:, 1]
        prob_by_drw[target_drw] = dict(zip(test_slice["num"], preds))

    return eval_drws, prob_by_drw


def passes_stat_filter(picked: list[int]) -> bool:
    """역대 당첨 번호 주요 분포 구간(합계 100~175, 극단적 홀짝·고저 편향 제외) 통과 여부"""
    total_sum = sum(picked)
    odd_cnt = sum(1 for x in picked if x % 2 == 1)
    low_cnt = sum(1 for x in picked if x <= 22)
    return (100 <= total_sum <= 175) and (odd_cnt not in (0, 6)) and (low_cnt not in (0, 6))


def recommend_games(
    n_games: int,
    rng: np.random.Generator,
    proba_by_num: dict[int, float] | None = None,
    use_filter: bool = False,
) -> list[list[int]]:
    """
    4개 전략 통합 조합 생성기:
    - proba_by_num 지정 + use_filter=True  -> ML + 통계 필터
    - proba_by_num 지정 + use_filter=False -> 순수 ML 확률 (필터 없음)
    - proba_by_num=None + use_filter=True  -> 순수 통계 필터 (균등 확률)
    - proba_by_num=None + use_filter=False -> 완전 무작위 기준선
    """
    nums = np.arange(1, 46)
    probs = None
    if proba_by_num is not None:
        raw = np.array([proba_by_num[int(n)] for n in nums], dtype=float)
        raw = np.clip(raw, 1e-6, None)
        probs = raw / raw.sum()

    games = []
    seen = set()
    guard = 0
    while len(games) < n_games and guard < 5000:
        guard += 1
        picked = sorted(rng.choice(nums, size=6, replace=False, p=probs).tolist())
        if use_filter and not passes_stat_filter(picked):
            continue
        key = tuple(picked)
        if key not in seen:
            seen.add(key)
            games.append(picked)

    while len(games) < n_games:
        picked = sorted(rng.choice(nums, size=6, replace=False, p=probs).tolist())
        key = tuple(picked)
        if key not in seen:
            seen.add(key)
            games.append(picked)

    return games


def recommend_ml_games(
    proba_by_num: dict[int, float],
    n_games: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """weekly_notify.py 호환용 래퍼 (ML + 통계 필터 전략)"""
    return recommend_games(n_games=n_games, rng=rng, proba_by_num=proba_by_num, use_filter=True)


def aggregate_seed_run(records: list[dict], seed: int, strategy_name: str) -> dict:
    df = pd.DataFrame(records)
    total_cost = int(df["cost"].sum())
    total_payout = int(df["payout"].sum())
    total_profit = total_payout - total_cost
    overall_roi_pct = (total_profit / total_cost) * 100.0 if total_cost > 0 else 0.0
    draw_hit_rate_pct = float(df["any_hit"].mean() * 100.0) if len(df) > 0 else 0.0
    total_games = int(df["games"].sum())
    avg_matched = float(df["total_matched"].sum() / total_games) if total_games > 0 else 0.0

    return {
        "seed": seed,
        "전략": strategy_name,
        "1등": int(df["hit_1st"].sum()),
        "2등": int(df["hit_2nd"].sum()),
        "3등": int(df["hit_3rd"].sum()),
        "4등": int(df["hit_4th"].sum()),
        "5등": int(df["hit_5th"].sum()),
        "회차당_당첨률(%)": draw_hit_rate_pct,
        "평균_일치개수": avg_matched,
        "총구매액": total_cost,
        "총당첨금": total_payout,
        "순손익": total_profit,
        "누적수익률(%)": overall_roi_pct,
        "회차평균수익률(%)": float(df["roi_pct"].mean()),
    }


def run_multi_seed_backtest(
    df_draws: pd.DataFrame,
    seeds: list[int],
    window_size: int = 150,
    test_draws: int = 50,
    games_per_draw: int = 10,
    lookback: int = 20,
    prize_csv_path: str = "lotto_prizes.csv",
    ticket_price: int = 1_000,
    strategies: list[tuple[str, str, int]] | None = None,
):
    active_strategies = strategies if strategies is not None else STRATEGIES

    df_sorted = df_draws.sort_values("drwNo").reset_index(drop=True)
    if df_sorted["drwNo"].duplicated().any() or not 0 < test_draws <= len(df_sorted):
        raise ValueError("중복 회차 또는 잘못된 평가 구간입니다.")
    if any(mode in {"ml_filter", "ml_only", "k_dpp"} for _, mode, _ in active_strategies):
        eval_drws, prob_by_drw = precompute_rolling_probabilities(
            df_sorted, window_size=window_size, test_draws=test_draws, lookback=lookback
        )
    else:
        eval_drws = df_sorted["drwNo"].tail(test_draws).astype(int).tolist()
        prob_by_drw = {}
    prize_by_drw = load_or_update_prizes_csv(eval_drws, csv_path=prize_csv_path)
    all_drw_nos = df_sorted["drwNo"].astype(int).tolist()
    all_nums_list = df_sorted["nums"].tolist()
    drw_to_idx = {d: idx for idx, d in enumerate(all_drw_nos)}

    drw_to_actual = {
        int(row["drwNo"]): (
            set(row["nums"]),
            int(row["bnusNo"]) if pd.notna(row["bnusNo"]) else None,
        )
        for _, row in df_sorted.iterrows()
    }

    # 회차별 고도화 알고리즘 인과 컨텍스트(strictly < target_drw) 1회 사전 계산
    anti_pop_ctx_by_drw: dict[int, dict] = {}
    dpp_kernel_by_drw: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ising_params_by_drw: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    dirichlet_probs_by_drw: dict[int, np.ndarray] = {}

    active_modes = {mode for _, mode, _ in active_strategies}
    need_anti_pop = bool(active_modes & {"anti_pop", "covering_anti_pop"})
    need_dirichlet = bool(active_modes & {"dirichlet_ising", "covering_dirichlet", "covering_anti_pop"})
    for target_drw in eval_drws:
        t_idx = drw_to_idx[target_drw]
        past_draws = all_nums_list[:t_idx]
        past_drw_nos = all_drw_nos[:t_idx]

        if need_anti_pop:
            causal_prizes = {d: pm for d, pm in prize_by_drw.items() if d < target_drw}
            anti_pop_ctx_by_drw[target_drw] = build_anti_popularity_context(
                history_draws=past_draws,
                history_drw_nos=past_drw_nos,
                prize_by_drw=causal_prizes,
            )
        if "k_dpp" in active_modes:
            dpp_kernel_by_drw[target_drw] = prepare_dpp_number_kernel(
                proba_by_num=prob_by_drw[target_drw],
            )
        if need_dirichlet:
            h_vec, j_mat, p_post, _ = fit_dirichlet_ising_params(past_draws)
            ising_params_by_drw[target_drw] = (h_vec, j_mat)
            dirichlet_probs_by_drw[target_drw] = p_post

    per_seed_rows = []

    for seed in seeds:
        rng_map = {name: np.random.default_rng(seed + offset) for name, _, offset in active_strategies}
        records_map = {name: [] for name, _, _ in active_strategies}

        for target_drw in eval_drws:
            actual_set, bonus_num = drw_to_actual[target_drw]
            prize_map = prize_by_drw[target_drw]
            prob_map = prob_by_drw.get(target_drw)

            for name, mode, _ in active_strategies:
                rng = rng_map[name]
                if mode == "ml_filter":
                    games = recommend_games(games_per_draw, rng, proba_by_num=prob_map, use_filter=True)
                elif mode == "ml_only":
                    games = recommend_games(games_per_draw, rng, proba_by_num=prob_map, use_filter=False)
                elif mode == "filter_only":
                    games = recommend_games(games_per_draw, rng, proba_by_num=None, use_filter=True)
                elif mode == "random":
                    games = recommend_games(games_per_draw, rng, proba_by_num=None, use_filter=False)
                elif mode == "anti_pop":
                    games = recommend_anti_popularity_ev(
                        n_games=games_per_draw,
                        rng=rng,
                        history_draws=[],
                        history_drw_nos=[],
                        precomputed_ctx=anti_pop_ctx_by_drw[target_drw],
                    )
                elif mode == "covering":
                    games = recommend_covering_uniform(
                        n_games=games_per_draw,
                        rng=rng,
                    )
                elif mode == "covering_dirichlet":
                    games = recommend_covering_dirichlet(
                        n_games=games_per_draw,
                        rng=rng,
                        dirichlet_probs=dirichlet_probs_by_drw[target_drw],
                    )
                elif mode == "covering_anti_pop":
                    games = recommend_covering_anti_pop(
                        n_games=games_per_draw,
                        rng=rng,
                        dirichlet_probs=dirichlet_probs_by_drw[target_drw],
                        anti_pop_ctx=anti_pop_ctx_by_drw[target_drw],
                    )
                elif mode == "k_dpp":
                    games = recommend_k_dpp(
                        n_games=games_per_draw,
                        rng=rng,
                        proba_by_num=prob_map,
                        precomputed_kernel=dpp_kernel_by_drw[target_drw],
                    )
                elif mode == "dirichlet_ising":
                    h_vec, j_mat = ising_params_by_drw[target_drw]
                    games = recommend_dirichlet_ising_mcmc(
                        n_games=games_per_draw,
                        rng=rng,
                        h=h_vec,
                        J=j_mat,
                    )
                else:
                    raise ValueError(f"알 수 없는 전략 모드: {mode}")

                records_map[name].append(
                    evaluate_games(games, actual_set, bonus_num, prize_map, ticket_price)
                )

        for name, _, _ in active_strategies:
            per_seed_rows.append(aggregate_seed_run(records_map[name], seed, name))

    per_seed_df = pd.DataFrame(per_seed_rows)
    strategy_order = [name for name, _, _ in active_strategies]

    agg_summary = (
        per_seed_df
        .groupby("전략", sort=False)
        .agg(
            시드수=("seed", "count"),
            회차당_당첨률=("회차당_당첨률(%)", "mean"),
            평균_일치개수=("평균_일치개수", "mean"),
            평균_1등=("1등", "mean"),
            평균_2등=("2등", "mean"),
            평균_3등=("3등", "mean"),
            평균_4등=("4등", "mean"),
            평균_5등=("5등", "mean"),
            평균_당첨금=("총당첨금", "mean"),
            평균_순손익=("순손익", "mean"),
            평균_수익률=("누적수익률(%)", "mean"),
            수익률_표준편차=("누적수익률(%)", "std"),
        )
        .reindex(strategy_order)
        .reset_index()
    )

    for col in [
        "회차당_당첨률",
        "평균_1등",
        "평균_2등",
        "평균_3등",
        "평균_4등",
        "평균_5등",
        "평균_수익률",
        "수익률_표준편차",
    ]:
        agg_summary[col] = agg_summary[col].round(3)
    agg_summary["평균_일치개수"] = agg_summary["평균_일치개수"].round(4)
    for col in ["평균_당첨금", "평균_순손익"]:
        agg_summary[col] = agg_summary[col].round(0).astype(int)

    roi_pivot = (
        per_seed_df
        .pivot(index="seed", columns="전략", values="누적수익률(%)")
        .reindex(columns=strategy_order)
        .round(2)
    )
    hit_rate_pivot = (
        per_seed_df
        .pivot(index="seed", columns="전략", values="회차당_당첨률(%)")
        .reindex(columns=strategy_order)
    )

    vs_baseline_rows = []
    if BASELINE_NAME in roi_pivot.columns:
        baseline_roi = roi_pivot[BASELINE_NAME]
        baseline_hr = hit_rate_pivot[BASELINE_NAME]
        for name in strategy_order:
            if name == BASELINE_NAME:
                continue
            diff = roi_pivot[name] - baseline_roi
            hr_diff = hit_rate_pivot[name] - baseline_hr
            wins = int((diff > 0).sum())
            losses = int((diff < 0).sum())
            ties = int((diff == 0).sum())
            vs_baseline_rows.append({
                "비교전략": name,
                "ROI_평균차이(%p)": round(float(diff.mean()), 2),
                "당첨률_차이(%p)": round(float(hr_diff.mean()), 2),
                "우세(승)": wins,
                "열세(패)": losses,
                "무승부": ties,
                "승률(%)": round(wins / len(seeds) * 100.0, 1),
            })
    vs_baseline_df = pd.DataFrame(vs_baseline_rows)

    return agg_summary, vs_baseline_df, roi_pivot, per_seed_df


def configure_korean_font() -> bool:
    """설치된 한글 폰트를 자동 적용하고, 적용 성공 여부를 반환합니다."""
    plt.rcParams["axes.unicode_minus"] = False
    preferred_fonts = [
        "Malgun Gothic",      # Windows
        "AppleGothic",        # macOS
        "NanumGothic",        # Linux (fonts-nanum)
        "NanumBarunGothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for font_name in preferred_fonts:
        if font_name in installed:
            plt.rcParams["font.family"] = font_name
            return True
    return False


def save_backtest_charts(
    agg_summary: pd.DataFrame,
    roi_pivot: pd.DataFrame,
    output_dir: str = "charts",
) -> tuple[Path, Path]:
    """
    4개 전략의 백테스팅 결과를 2개의 PNG 이미지로 저장합니다.
    1) roi_boxplot.png  : 시드별 누적 수익률(%) 분포 박스플롯 + 개별 시드 산점도
    2) avg_hits_bar.png : 전략별 평균 등수 적중 횟수 (5등 / 1~4등 2분할 막대그래프)
    """
    has_kr_font = configure_korean_font()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    strategy_order = list(roi_pivot.columns)
    en_label_map = {
        "ML + 통계 필터": "ML + Filter",
        "순수 ML 확률 (필터 없음)": "ML Only",
        "순수 통계 필터 (균등 확률)": "Filter Only",
        "완전 무작위 기준선": "Random Baseline",
        "1. 파리뮤추얼 EV (Anti-Pop)": "1. Anti-Pop EV",
        "2. 커버링 휠링 (균등)": "2. Covering (Unif)",
        "2-A. 커버링 + Dirichlet 축소": "2-A. Covering+Dir",
        "2-B. 커버링 + Anti-Pop 하이브리드": "2-B. Covering+AP",
        "3. 2단계 k-DPP": "3. Two-Level k-DPP",
        "4. Dirichlet-Ising MCMC": "4. Dirichlet-Ising",
    }
    for n in (10, 30):
        for ko, en in (("무작위", "Random"), ("균등 설계", "Design"), ("통합 정책", "Policy")):
            en_label_map[f"{n}게임 {ko}"] = f"{n} {en}"
    display_labels = (
        strategy_order
        if has_kr_font
        else [en_label_map.get(s, s) for s in strategy_order]
    )
    palette = [
        "#2563EB", "#0EA5E9", "#10B981", "#64748B",
        "#F59E0B", "#EF4444", "#D97706", "#DC2626", "#8B5CF6", "#EC4899",
    ]
    colors = [palette[i % len(palette)] for i in range(len(strategy_order))]
    n_seeds = len(roi_pivot)
    n_strats = len(strategy_order)

    # 1. 시드별 누적 수익률(%) 분포 박스플롯
    fig, ax = plt.subplots(figsize=(max(10, 1.55 * n_strats), 6.2))
    data_list = [roi_pivot[col].dropna().values for col in strategy_order]

    bp = ax.boxplot(
        data_list,
        tick_labels=display_labels,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "#DC2626",
            "markeredgecolor": "#FFFFFF",
            "markersize": 7,
        },
        medianprops={"color": "#111827", "linewidth": 2.0},
        whiskerprops={"color": "#4B5563", "linewidth": 1.2},
        capprops={"color": "#4B5563", "linewidth": 1.2},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.4},
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.6)

    jitter_rng = np.random.default_rng(0)
    for idx, (vals, color) in enumerate(zip(data_list, colors), start=1):
        jitter_x = idx + jitter_rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(jitter_x, vals, color=color, alpha=0.55, s=22, zorder=3)

        mean_val = float(np.mean(vals))
        ax.annotate(
            f"{mean_val:+.1f}%",
            xy=(idx, mean_val),
            xytext=(10, 4),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color="#B91C1C",
        )

    ax.axhline(
        0.0,
        color="#111827",
        linestyle="--",
        linewidth=1.1,
        alpha=0.7,
        label="손익분기점 (0%)" if has_kr_font else "Break-even (0%)",
    )
    ax.axhline(
        -50.0,
        color="#F59E0B",
        linestyle=":",
        linewidth=1.4,
        alpha=0.9,
        label="이론 기대수익률 (-50%)" if has_kr_font else "Theoretical Expected (-50%)",
    )

    ax.set_title(
        f"{n_strats}개 전략 시드별 누적 수익률(%) 분포 ({n_seeds}회 반복)"
        if has_kr_font
        else f"Cumulative ROI (%) Distribution Across {n_seeds} Seeds ({n_strats} Strategies)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("누적 수익률 (%)" if has_kr_font else "Cumulative ROI (%)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()

    roi_path = out_path / "roi_boxplot.png"
    fig.savefig(roi_path, dpi=150)
    plt.close(fig)

    # 2. 평균 등수별 적중 횟수 막대그래프 (좌: 5등 / 우: 1~4등)
    summary_indexed = agg_summary.set_index("전략").reindex(strategy_order)

    fig, (ax_5th, ax_high) = plt.subplots(
        1, 2, figsize=(max(13, 1.8 * n_strats), 5.8), gridspec_kw={"width_ratios": [1.0, 1.5]}
    )

    vals_5th = summary_indexed["평균_5등"].values
    x_pos = np.arange(len(strategy_order))
    bars_5th = ax_5th.bar(x_pos, vals_5th, color=colors, width=0.58, alpha=0.88)

    for bar, val in zip(bars_5th, vals_5th):
        ax_5th.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals_5th.max() * 0.02, 0.1),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax_5th.set_title("5등 평균 적중 횟수" if has_kr_font else "Avg 5th Prize Hits", fontsize=12, fontweight="bold")
    ax_5th.set_ylabel("시드당 평균 적중 횟수" if has_kr_font else "Avg Hits per Seed", fontsize=10.5)
    ax_5th.set_xticks(x_pos)
    ax_5th.set_xticklabels(display_labels, rotation=15, ha="right", fontsize=9.5)
    ax_5th.set_ylim(0, max(vals_5th.max() * 1.18, 1.0))
    ax_5th.grid(axis="y", linestyle="--", alpha=0.35)

    high_cols = ["평균_4등", "평균_3등", "평균_2등", "평균_1등"]
    high_labels = ["4등", "3등", "2등", "1등"] if has_kr_font else ["4th", "3rd", "2nd", "1st"]
    x_rank = np.arange(len(high_cols))
    bar_width = min(0.19, 0.80 / max(n_strats, 1))

    max_high = float(summary_indexed[high_cols].to_numpy().max())
    for s_idx, (strat, label, color) in enumerate(zip(strategy_order, display_labels, colors)):
        offset = (s_idx - (len(strategy_order) - 1) / 2) * bar_width
        vals = [float(summary_indexed.loc[strat, col]) for col in high_cols]
        bars = ax_high.bar(x_rank + offset, vals, width=bar_width, label=label, color=color, alpha=0.88)

        for bar, val in zip(bars, vals):
            if val > 0:
                ax_high.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(max_high * 0.02, 0.01),
                    f"{val:.2f}" if val >= 0.1 else f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax_high.set_title("1~4등 평균 적중 횟수" if has_kr_font else "Avg 1st-4th Prize Hits", fontsize=12, fontweight="bold")
    ax_high.set_xticks(x_rank)
    ax_high.set_xticklabels(high_labels, fontsize=10.5)
    ax_high.set_ylim(0, max(max_high * 1.25, 0.2))
    ax_high.grid(axis="y", linestyle="--", alpha=0.35)
    ax_high.legend(loc="upper right", fontsize=9, frameon=True)

    fig.suptitle(
        f"{n_strats}개 전략 평균 등수별 적중 횟수 비교 ({n_seeds}회 반복)"
        if has_kr_font
        else f"Average Hits by Prize Rank ({n_seeds} Seeds)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    hits_path = out_path / "avg_hits_bar.png"
    fig.savefig(hits_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return roi_path, hits_path


def send_telegram_photo(
    image_path: str | Path,
    caption: str = "",
    timeout: int = 20,
) -> bool:
    """로컬 이미지 파일(PNG/JPG)을 텔레그램 sendPhoto API로 전송합니다."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print(f"[안내] 텔레그램 환경변수가 없어 이미지 전송을 건너뜁니다: {image_path}")
        return False

    path = Path(image_path)
    if not path.exists():
        print(f"[경고] 전송할 이미지 파일을 찾을 수 없습니다: {path.resolve()}")
        return False

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    safe_caption = caption[:1024]

    with path.open("rb") as photo_file:
        res = requests.post(
            url,
            data={"chat_id": chat_id, "caption": safe_caption},
            files={"photo": (path.name, photo_file, "image/png")},
            timeout=timeout,
        )

    res.raise_for_status()
    print(f"[완료] 텔레그램 이미지 전송 성공: {path.name}")
    return True


def send_backtest_charts_to_telegram(
    roi_img: str | Path,
    hits_img: str | Path,
    agg_summary: pd.DataFrame | None = None,
    n_seeds: int | None = None,
) -> None:
    """수익률 박스플롯과 평균 적중 막대그래프 2장을 텔레그램으로 순차 전송합니다."""
    seed_note = f" ({n_seeds}개 시드 반복)" if n_seeds is not None else ""

    n_strats = len(agg_summary) if agg_summary is not None and not agg_summary.empty else len(STRATEGIES)
    roi_caption_lines = [f"📊 {n_strats}개 전략 누적 수익률(%) 분포{seed_note}"]
    hits_caption_lines = [f"🎯 {n_strats}개 전략 평균 등수별 적중 횟수{seed_note}"]

    if agg_summary is not None and not agg_summary.empty:
        for _, row in agg_summary.iterrows():
            roi_caption_lines.append(
                f"• {row['전략']}: 평균 {row['평균_수익률']:+.2f}% (표준편차 {row['수익률_표준편차']:.2f}%)"
            )
            hits_caption_lines.append(
                f"• {row['전략']}: 5등 {row['평균_5등']:.2f} | 4등 {row['평균_4등']:.2f} | 3등 {row['평균_3등']:.3f}"
            )

    send_telegram_photo(roi_img, caption="\n".join(roi_caption_lines))
    time.sleep(0.5)
    send_telegram_photo(hits_img, caption="\n".join(hits_caption_lines))


def legacy_main(args):
    df_draws = load_or_update_lotto_csv(
        csv_path="lotto_history.csv",
        start_drw=None,
        initial_window=240,
    )

    seed_list = list(range(1, args.seeds + 1))

    agg_summary, vs_baseline_df, roi_pivot, per_seed_df = run_multi_seed_backtest(
        df_draws=df_draws,
        seeds=seed_list,
        window_size=150,
        test_draws=args.draws,
        games_per_draw=args.games or 10,
        lookback=20,
        prize_csv_path="lotto_prizes.csv",
        ticket_price=1_000,
    )

    print(f"\n=== {len(STRATEGIES)}개 전략 멀티 시드({len(seed_list)}회, 대체 당첨금 포함 가능) 평균 성과 비교 ===")
    print(agg_summary.to_string(index=False))

    print(f"\n=== '{BASELINE_NAME}' 대비 전략별 맞대결(Head-to-Head) 결과 ===")
    print(vs_baseline_df.to_string(index=False))

    print(f"\n=== 시드별 {len(STRATEGIES)}개 전략 누적 수익률(%) 상세 비교 (상위 10개 시드) ===")
    print(roi_pivot.head(10).reset_index().to_string(index=False))

    roi_img, hits_img = save_backtest_charts(
        agg_summary=agg_summary,
        roi_pivot=roi_pivot,
        output_dir=args.output,
    )
    print(
        f"\n[차트 저장 완료]\n"
        f"- 수익률 박스플롯: {roi_img.resolve()}\n"
        f"- 평균 적중 막대그래프: {hits_img.resolve()}"
    )

    if not args.telegram:
        return
    send_backtest_charts_to_telegram(
        roi_img=roi_img,
        hits_img=hits_img,
        agg_summary=agg_summary,
        n_seeds=len(seed_list),
    )


def validation_main(args):
    from lotto_market import read_market, sync_market
    from lotto_scoring import actual_prizes, read_history
    from lotto_validation import chart_tables, run_portfolio_backtest, write_report

    if args.refresh:
        history = load_or_update_lotto_csv(initial_window=400)
        market = sync_market(history)
    else:
        history, market = read_history(), read_market()
    records, panel = run_portfolio_backtest(
        history, market, actual_prizes(), draws=args.draws, seeds=args.seeds,
        sizes=(args.games,) if args.games else (10, 30),
    )
    from lotto_validation import plot_intervals

    summary_table = write_report(records, panel, args.output)
    if configure_korean_font():
        plot_intervals(summary_table, records, panel, args.output)
    if records.roi.notna().any():
        summary, roi = chart_tables(records)
        roi_img, hits_img = save_backtest_charts(summary, roi, output_dir=args.output)
        if args.telegram:
            send_backtest_charts_to_telegram(roi_img, hits_img, summary, args.seeds)
    else:
        print("[안내] 실제 당첨금 데이터가 없어 수익률 차트를 생략했습니다.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="로또 6/45 통합 검증 (기본은 로컬 캐시)")
    parser.add_argument("--draws", type=int, help="통합 200회, 기존 50회")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--games", type=int, choices=(10, 30), help="기본값은 두 예산 모두 비교")
    parser.add_argument("--output", default="charts")
    parser.add_argument("--refresh", action="store_true", help="검증 전에 공식 데이터 갱신")
    parser.add_argument("--telegram", action="store_true", help="생성한 차트 전송")
    parser.add_argument("--legacy", action="store_true", help="기존 10개 전략 온라인 백테스트")
    args = parser.parse_args()
    if args.draws is None:
        args.draws = 50 if args.legacy else 200
    if args.legacy:
        legacy_main(args)
    else:
        validation_main(args)
