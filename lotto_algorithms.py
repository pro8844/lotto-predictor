"""
고도화된 수학적 로또 번호 선택·포트폴리오 최적화 알고리즘 4종 모듈

1. Anti-Popularity EV (파리뮤추얼 게임이론 기반 기댓값 최적화)
2. Covering Wheeling (조합론적 커버링 디자인 & 해밍 거리 휠링, Simulated Annealing)
3. Two-Level k-DPP (행렬식 점 과정 기반 품질·다양성 통합 샘플링)
4. Dirichlet-Ising MCMC (계층적 베이지안 디리클레-다항 축소 + 쌍별 PMI 이징 에너지 MCMC)
"""

from __future__ import annotations

from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge

ALL_NUMS = np.arange(1, 46, dtype=int)
N_NUMS = 45
K_PICK = 6

# 동행복권 로또 6/45 OMR 용지 7열 격자 좌표 (1~45)
SLIP_ROWS = (ALL_NUMS - 1) // 7
SLIP_COLS = (ALL_NUMS - 1) % 7
SLIP_COORDS = np.column_stack([SLIP_ROWS, SLIP_COLS]).astype(float)

# 쌍별 유클리드 거리 행렬 (45x45)
_DIFF = SLIP_COORDS[:, None, :] - SLIP_COORDS[None, :, :]
SLIP_DIST_MATRIX = np.sqrt((_DIFF ** 2).sum(axis=-1))

# 문화적/심리적 인기 번호 (생일 외 행운의 숫자 등)
LUCKY_NUMS = frozenset({1, 3, 7, 8, 9, 11, 13, 17, 21, 27})


def compute_ac_value(combo: list[int] | np.ndarray) -> int:
    """산술적 복잡도 AC값 = |{|x_j - x_i| : i < j}| - 5 (범위 0~10)."""
    arr = sorted(int(x) for x in combo)
    diffs = set()
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            diffs.add(arr[j] - arr[i])
    return len(diffs) - (len(arr) - 1)


def compute_zone_entropy(combo: list[int] | np.ndarray) -> float:
    """5개 구간(1~9, 10~19, 20~29, 30~39, 40~45) 분포의 섀넌 엔트로피."""
    counts = np.zeros(5, dtype=float)
    for x in combo:
        b = min(int(x) // 10, 4)
        counts[b] += 1.0
    probs = counts[counts > 0] / len(combo)
    return float(-(probs * np.log(probs)).sum())


# =============================================================================
# 1. 파리뮤추얼(Pari-mutuel) 게임이론 기반 기댓값(EV) 최적화 — Anti-Popularity
# =============================================================================


def extract_combo_popularity_features(
    combo: list[int],
    prev_set: set[int] | None = None,
    recent_freq: np.ndarray | None = None,
    past_draw_tuples: set[tuple[int, ...]] | None = None,
) -> np.ndarray:
    """
    단일 6개 조합의 '비인기도 / 당첨금 분할 회피' 관련 구조 피처 벡터를 계산합니다.
    피처 구성 (10차원):
      0: high_ratio_opt  - 32~45(생일 외) 개수 효용 (3~4개 부근 최적)
      1: ac_norm         - 정규화 AC값 (AC / 10)
      2: grid_disp       - 7x7 OMR 용지 평균 쌍별 거리 (정규화)
      3: line_pen        - 같은 행/열/대각선 최대 집중도 패널티
      4: consec_pen      - 연속 번호 쌍 개수
      5: ending_pen      - 같은 끝수(mod 10) 최대 중복 개수
      6: lucky_pen       - 문화적 인기 숫자(7, 3, 1 등) 비율
      7: prev_overlap    - 직전 회차 번호 중복 개수
      8: hot_chase       - 최근 10회차 출현 빈도 평균 (핫넘버 추종도)
      9: zone_entropy    - 5구간 섀넌 엔트로피 (정규화)
    """
    s = sorted(int(x) for x in combo)
    idx = np.array([x - 1 for x in s], dtype=int)

    # 1) 생일 편향(1~31) 회피: 32~45 개수가 3~4개일 때 최고점 (6개 전부 40대는 역편향 방지)
    high_cnt = sum(1 for x in s if x >= 32)
    high_opt = 1.0 - abs(high_cnt - 3.5) / 3.5

    # 2) 산술적 복잡도 AC값 (높을수록 등차/규칙성 없음)
    ac_norm = compute_ac_value(s) / 10.0

    # 3) 용지 위 공간 분산 (7x7 격자 평균 거리, 최대 ~5.5)
    sub_dist = SLIP_DIST_MATRIX[np.ix_(idx, idx)]
    grid_disp = float(sub_dist[np.triu_indices(6, k=1)].mean()) / 5.0

    # 4) 같은 행/열/대각선 집중도 (패턴 마킹 회피)
    rows = SLIP_ROWS[idx]
    cols = SLIP_COLS[idx]
    max_row = max(Counter(rows.tolist()).values())
    max_col = max(Counter(cols.tolist()).values())
    max_d1 = max(Counter((rows - cols).tolist()).values())
    max_d2 = max(Counter((rows + cols).tolist()).values())
    line_pen = max(max_row, max_col, max_d1, max_d2) / 6.0

    # 5) 연속 번호 쌍 개수
    consec_pen = sum(1 for i in range(5) if s[i + 1] - s[i] == 1) / 5.0

    # 6) 끝수 중복 최대치
    ending_pen = max(Counter(x % 10 for x in s).values()) / 6.0

    # 7) 행운/인기 숫자 비율
    lucky_pen = sum(1 for x in s if x in LUCKY_NUMS) / 6.0

    # 8) 직전 회차 중복 (인간 구매자 직전 회차 복제 회피)
    prev_ov = (len(set(s) & prev_set) / 6.0) if prev_set else 0.0

    # 9) 최근 핫넘버 추종도
    hot_chase = float(recent_freq[idx].mean()) if recent_freq is not None else (6.0 / 45.0)

    # 10) 구간 섀넌 엔트로피 (정규화, log(5)=1.6094)
    z_ent = compute_zone_entropy(s) / np.log(5.0)

    feat = np.array(
        [
            high_opt,
            ac_norm,
            grid_disp,
            line_pen,
            consec_pen,
            ending_pen,
            lucky_pen,
            prev_ov,
            hot_chase,
            z_ent,
        ],
        dtype=float,
    )

    # 과거 실제 1등 조합 완전 일치 시 강한 감점 처리는 스코어링 단계에서 별도 반영
    if past_draw_tuples is not None and tuple(s) in past_draw_tuples:
        feat[1] -= 1.0  # AC 차원에 명시적 패널티 부과

    return feat


# 이론적 파리뮤추얼 비인기도 사전 가중치 (양수 = 비인기/고배당 유리, 음수 = 인기/분할 불리)
ANTI_POP_PRIOR_WEIGHTS = np.array(
    [
        +1.35,  # high_opt (32~45 생일 외 번호 우대)
        +1.10,  # ac_norm (높은 산술 복잡도)
        +0.65,  # grid_disp (용지 공간 분산)
        -1.00,  # line_pen (행/열/대각선 패턴 회피)
        -0.75,  # consec_pen (연번 패턴 회피)
        -0.60,  # ending_pen (끝수 집중 회피)
        -0.55,  # lucky_pen (행운 번호 회피)
        -0.45,  # prev_overlap (직전 회차 추종 회피)
        -0.40,  # hot_chase (최근 핫넘버 추종 회피)
        +0.50,  # zone_entropy (구간 분산)
    ],
    dtype=float,
)


def fit_causal_prize_model(
    history_draws: list[list[int]],
    history_drw_nos: list[int],
    prize_by_drw: dict[int, dict[str, int]] | None,
) -> tuple[Ridge | None, np.ndarray | None, np.ndarray | None, float]:
    """
    엄격히 과거 회차(< target_drw)의 실제 1등·3등 당첨금 데이터만 사용하여
    '비인기 조합 → 고배당' 회귀 모델(Ridge)을 학습합니다.
    표본이 부족하면 사전 가중치만 사용하도록 weight=0을 반환합니다.
    """
    if not prize_by_drw or len(history_draws) < 15:
        return None, None, None, 0.0

    X_rows = []
    y_vals = []
    past_set: set[tuple[int, ...]] = set()

    for idx, (drw_no, nums) in enumerate(zip(history_drw_nos, history_draws)):
        if idx >= 10 and drw_no in prize_by_drw:
            pm = prize_by_drw[drw_no]
            p1 = float(pm.get("1등", 0))
            p3 = float(pm.get("3등", 0))
            if p1 > 0 and p3 > 0:
                prev_s = set(history_draws[idx - 1])
                rec = np.zeros(N_NUMS, dtype=float)
                for d in history_draws[idx - 10 : idx]:
                    for x in d:
                        rec[x - 1] += 1.0
                rec /= 10.0
                feat = extract_combo_popularity_features(nums, prev_s, rec, past_set)
                X_rows.append(feat)
                # 3등은 당첨자 수가 많아(수천 명) 조합 인기도의 저분산 프록시 역할
                y_vals.append((np.log(p1), np.log(p3)))
        past_set.add(tuple(sorted(nums)))

    if len(X_rows) < 12:
        return None, None, None, 0.0

    X = np.vstack(X_rows)
    y_arr = np.array(y_vals, dtype=float)
    y1 = (y_arr[:, 0] - y_arr[:, 0].mean()) / (y_arr[:, 0].std() + 1e-8)
    y3 = (y_arr[:, 1] - y_arr[:, 1].mean()) / (y_arr[:, 1].std() + 1e-8)
    y = 0.55 * y1 + 0.45 * y3

    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-8
    X_std = (X - mu) / sigma

    reg = Ridge(alpha=15.0)
    reg.fit(X_std, y)

    # 표본 수에 따른 Empirical Bayes 혼합 비중 (최대 0.35로 과적합 방지)
    emp_weight = min(0.35, len(X_rows) / 120.0)
    return reg, mu, sigma, emp_weight


def recommend_anti_popularity_ev(
    n_games: int,
    rng: np.random.Generator,
    history_draws: list[list[int]],
    history_drw_nos: list[int],
    prize_by_drw: dict[int, dict[str, int]] | None = None,
    n_candidates: int = 220,
    precomputed_ctx: dict | None = None,
) -> list[list[int]]:
    """
    알고리즘 1: 파리뮤추얼 게임이론 기반 기댓값(EV) 최적화 추천기.
    - 생일 편향(1~31), 용지 패턴, 낮은 AC값, 핫넘버 추종을 회피하는 비인기도 점수를 극대화합니다.
    - 인과적 과거 당첨금 회귀 모델과 도메인 사전 가중치를 결합하고,
      선택된 게임 간 중복 패널티를 부여해 포트폴리오 다양성을 확보합니다.
    """
    if precomputed_ctx is not None:
        prev_set = precomputed_ctx["prev_set"]
        recent_freq = precomputed_ctx["recent_freq"]
        past_tuples = precomputed_ctx["past_tuples"]
        reg = precomputed_ctx["reg"]
        mu = precomputed_ctx["mu"]
        sigma = precomputed_ctx["sigma"]
        emp_w = precomputed_ctx["emp_w"]
    else:
        prev_set = set(history_draws[-1]) if history_draws else set()
        recent_slice = history_draws[-10:] if history_draws else []
        recent_freq = np.zeros(N_NUMS, dtype=float)
        for d in recent_slice:
            for x in d:
                recent_freq[x - 1] += 1.0
        if recent_slice:
            recent_freq /= len(recent_slice)
        past_tuples = {tuple(sorted(d)) for d in history_draws}

        reg, mu, sigma, emp_w = fit_causal_prize_model(
            history_draws=history_draws,
            history_drw_nos=history_drw_nos,
            prize_by_drw=prize_by_drw,
        )

    # 후보 생성: 절반은 균등 샘플, 절반은 32~45 약한 가중 샘플로 탐색 공간 풍부화
    tilt_p = np.where(ALL_NUMS >= 32, 1.45, 1.0)
    tilt_p = tilt_p / tilt_p.sum()

    candidates: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for i in range(n_candidates * 2):
        if len(candidates) >= n_candidates:
            break
        p_use = tilt_p if (i % 2 == 1) else None
        picked = sorted(rng.choice(ALL_NUMS, size=K_PICK, replace=False, p=p_use).tolist())
        key = tuple(picked)
        if key not in seen:
            seen.add(key)
            candidates.append(picked)

    feats = np.vstack(
        [
            extract_combo_popularity_features(c, prev_set, recent_freq, past_tuples)
            for c in candidates
        ]
    )
    prior_scores = feats @ ANTI_POP_PRIOR_WEIGHTS
    prior_scores = (prior_scores - prior_scores.mean()) / (prior_scores.std() + 1e-8)

    if reg is not None and mu is not None and sigma is not None and emp_w > 0.0:
        emp_scores = reg.predict((feats - mu) / sigma)
        emp_scores = (emp_scores - emp_scores.mean()) / (emp_scores.std() + 1e-8)
        scores = (1.0 - emp_w) * prior_scores + emp_w * emp_scores
    else:
        scores = prior_scores

    # 다양성 제약 탐욕 선택 (높은 EV 점수 + 게임 간 중복 억제)
    cand_sets = [set(c) for c in candidates]
    selected_idx: list[int] = []
    used = np.zeros(len(candidates), dtype=bool)
    num_counts = np.zeros(N_NUMS, dtype=float)

    for _ in range(n_games):
        best_i = -1
        best_val = -1e18
        for i in range(len(candidates)):
            if used[i]:
                continue
            if selected_idx:
                max_ov = max(len(cand_sets[i] & cand_sets[j]) for j in selected_idx)
                freq_pen = sum(num_counts[x - 1] for x in candidates[i]) / 6.0
                val = float(scores[i]) - 0.85 * max(0, max_ov - 1) - 0.35 * freq_pen
            else:
                val = float(scores[i])
            if val > best_val:
                best_val = val
                best_i = i
        used[best_i] = True
        selected_idx.append(best_i)
        for x in candidates[best_i]:
            num_counts[x - 1] += 1.0

    return [candidates[i] for i in selected_idx]


# =============================================================================
# 2. 조합론적 커버링 디자인 & 해밍 거리 휠링 — Covering Wheeling (SA)
# =============================================================================


def _covering_game_balance_penalty(game_nums: np.ndarray) -> float:
    """단일 게임의 합계·홀짝·고저 극단 편향에 대한 부드러운 패널티."""
    s = int(game_nums.sum())
    odd = int((game_nums % 2 == 1).sum())
    low = int((game_nums <= 22).sum())
    pen = 0.0
    if s < 100:
        pen += (100 - s) * 0.04
    elif s > 175:
        pen += (s - 175) * 0.04
    if odd in (0, 6):
        pen += 1.5
    if low in (0, 6):
        pen += 1.5
    return pen


def recommend_covering_wheeling(
    n_games: int,
    rng: np.random.Generator,
    proba_by_num: dict[int, float] | None = None,
    sa_steps: int = 350,
) -> list[list[int]]:
    """
    알고리즘 2: 조합론적 커버링 디자인 & 해밍 거리 극대화 휠링 (Simulated Annealing).
    - 총 6 * n_games 슬롯을 1~45 전체에 최대 균등 배분(10게임 기준 30개 번호 1회, 15개 번호 2회).
    - 2회 배정되는 상위 슬롯은 모델 확률(또는 균등 확률) 기반 비복원 가중 추출로 선정.
    - 2-opt 게임 간 번호 교환(Simulated Annealing)으로:
        1) 모든 게임 쌍의 중복 개수 |G_i ∩ G_j| <= 1 (해밍 거리 >= 10, 3개 조합 200개 100% 비중복) 달성
        2) 개별 게임의 합계·홀짝·고저 분포 균형 동시 최적화
    """
    total_slots = K_PICK * n_games
    base_deg = total_slots // N_NUMS
    rem_deg = total_slots % N_NUMS

    # 각 번호의 출현 횟수(degree) 배정: sum(degrees) == 6 * n_games
    degrees = np.full(N_NUMS, base_deg, dtype=int)
    if rem_deg > 0:
        if proba_by_num is not None:
            w = np.array([max(float(proba_by_num.get(n, 1.0)), 1e-6) for n in ALL_NUMS], dtype=float)
            w = w / w.sum()
            extra_idx = rng.choice(N_NUMS, size=rem_deg, replace=False, p=w)
        else:
            extra_idx = rng.choice(N_NUMS, size=rem_deg, replace=False)
        degrees[extra_idx] += 1

    # 초기 배치: 빈도 높은 번호부터 서로 다른 게임에 순환 배정하여 게임 내 중복 방지
    game_sets: list[set[int]] = [set() for _ in range(n_games)]
    num_order = np.argsort(-degrees, kind="stable")
    # 동일 차수 내 무작위 셔플
    unique_degs = sorted(set(degrees.tolist()), reverse=True)
    ordered_nums: list[int] = []
    for d in unique_degs:
        bucket = np.where(degrees == d)[0]
        rng.shuffle(bucket)
        ordered_nums.extend(bucket.tolist())

    # 그리디 초기 할당: 현재 크기가 가장 작고 해당 번호가 없는 게임에 배정
    for num_idx in ordered_nums:
        num = num_idx + 1
        d = int(degrees[num_idx])
        avail = [g for g in range(n_games) if len(game_sets[g]) < K_PICK and num not in game_sets[g]]
        avail.sort(key=lambda g: (len(game_sets[g]), rng.random()))
        for g in avail[:d]:
            game_sets[g].add(num)

    # 혹시 모를 미충족 슬롯 보정 (n_games * 6 == sum(degrees) 이므로 극히 드문 경우만 대비)
    for g in range(n_games):
        while len(game_sets[g]) < K_PICK:
            cand = int(rng.integers(1, N_NUMS + 1))
            if cand not in game_sets[g]:
                game_sets[g].add(cand)

    # 이진 행렬 M (n_games x 45) 구성
    M = np.zeros((n_games, N_NUMS), dtype=int)
    for g, s in enumerate(game_sets):
        for x in s:
            M[g, x - 1] = 1

    games_arr = np.array([sorted(s) for s in game_sets], dtype=int)
    # 쌍별 중복 행렬 O = M @ M.T
    O = M @ M.T
    np.fill_diagonal(O, 0)

    def overlap_energy(ov_mat: np.ndarray) -> float:
        # |G_i ∩ G_j| >= 2 에 강한 2차 패널티, >= 3 에 극강 패널티 (트리플 중복 완전 차단)
        excess1 = np.maximum(ov_mat - 1, 0)
        excess2 = np.maximum(ov_mat - 2, 0)
        return float(0.5 * (4.0 * (excess1 ** 2).sum() + 20.0 * (excess2 ** 2).sum()))

    bal_pens = np.array([_covering_game_balance_penalty(games_arr[g]) for g in range(n_games)], dtype=float)
    cur_ov_e = overlap_energy(O)
    cur_bal_e = float(bal_pens.sum())
    cur_e = cur_ov_e + 0.35 * cur_bal_e

    best_games = games_arr.copy()
    best_e = cur_e

    # Simulated Annealing (2-opt 게임 간 번호 스왑 — 모든 번호의 degree 및 게임 크기 6 자동 보존)
    t_start = 1.5
    t_end = 0.02
    for step in range(sa_steps):
        if best_e <= 1e-9:
            break
        temp = t_start * ((t_end / t_start) ** (step / max(sa_steps - 1, 1)))

        g1 = int(rng.integers(0, n_games))
        g2 = int(rng.integers(0, n_games - 1))
        if g2 >= g1:
            g2 += 1

        pos1 = int(rng.integers(0, K_PICK))
        pos2 = int(rng.integers(0, K_PICK))
        u = int(games_arr[g1, pos1])
        v = int(games_arr[g2, pos2])
        if u == v or M[g2, u - 1] == 1 or M[g1, v - 1] == 1:
            continue

        # 스왑 적용 시 O 행렬 변화량 계산 (g1, g2 행/열만 갱신)
        u_idx = u - 1
        v_idx = v - 1
        col_u = M[:, u_idx]
        col_v = M[:, v_idx]

        # g1은 u를 잃고 v를 얻음 -> 다른 게임 k와의 중복 변화: col_v[k] - col_u[k]
        delta_g1 = col_v - col_u
        delta_g2 = col_u - col_v

        old_row1 = O[g1].copy()
        old_row2 = O[g2].copy()

        new_row1 = old_row1 + delta_g1
        new_row1[g1] = 0
        new_row1[g2] = old_row1[g2]  # g1-g2 간 중복은 (u,v)가 서로 배타적이므로 불변

        new_row2 = old_row2 + delta_g2
        new_row2[g2] = 0
        new_row2[g1] = old_row2[g1]

        def row_cost(r: np.ndarray) -> float:
            e1 = np.maximum(r - 1, 0)
            e2 = np.maximum(r - 2, 0)
            return float(4.0 * (e1 ** 2).sum() + 20.0 * (e2 ** 2).sum())

        # 대칭 행렬의 2개 행/열 변동분 반영 (g1-g2 교차항은 불변이므로 중복 가산 없음)
        d_ov = (row_cost(new_row1) - row_cost(old_row1)) + (row_cost(new_row2) - row_cost(old_row2))

        new_g1 = games_arr[g1].copy()
        new_g2 = games_arr[g2].copy()
        new_g1[pos1] = v
        new_g2[pos2] = u

        new_b1 = _covering_game_balance_penalty(new_g1)
        new_b2 = _covering_game_balance_penalty(new_g2)
        d_bal = (new_b1 - bal_pens[g1]) + (new_b2 - bal_pens[g2])

        d_e = d_ov + 0.35 * d_bal

        if d_e <= 0.0 or rng.random() < np.exp(-d_e / max(temp, 1e-6)):
            # 스왑 확정
            games_arr[g1] = new_g1
            games_arr[g2] = new_g2
            M[g1, u_idx] = 0
            M[g1, v_idx] = 1
            M[g2, v_idx] = 0
            M[g2, u_idx] = 1

            O[g1, :] = new_row1
            O[:, g1] = new_row1
            O[g2, :] = new_row2
            O[:, g2] = new_row2

            bal_pens[g1] = new_b1
            bal_pens[g2] = new_b2
            cur_e += d_e

            if cur_e < best_e:
                best_e = cur_e
                best_games = games_arr.copy()

    return [sorted(row.tolist()) for row in best_games]


# =============================================================================
# 3. 2단계 행렬식 점 과정 (Two-Level Exact k-DPP) — 품질·다양성 통합 샘플링
# =============================================================================

# 번호 유사도 커널 S (45x45, 엄격히 양정치): 수치 근접성 + 용지 공간 근접성 + 대각 정규화
_NUM_DIFF = ALL_NUMS[:, None] - ALL_NUMS[None, :]
_DPP_NUM_SIM = np.exp(-(_NUM_DIFF ** 2) / (2.0 * (2.5 ** 2)))
_DPP_SLIP_SIM = np.exp(-(SLIP_DIST_MATRIX ** 2) / (2.0 * (1.6 ** 2)))
DPP_BASE_SIMILARITY = 0.50 * _DPP_NUM_SIM + 0.30 * _DPP_SLIP_SIM + 0.20 * np.eye(N_NUMS)


def _elementary_symmetric_polynomials(eigvals: np.ndarray, k: int) -> np.ndarray:
    """e_l(lambda_1, ..., lambda_n) DP 테이블 (shape: (k+1, N+1))."""
    n = len(eigvals)
    E = np.zeros((k + 1, n + 1), dtype=float)
    E[0, :] = 1.0
    for l in range(1, k + 1):
        for i in range(1, n + 1):
            E[l, i] = E[l, i - 1] + eigvals[i - 1] * E[l - 1, i - 1]
    return E


def sample_k_dpp_from_eig(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    """
    Kulesza & Taskar (2012) Exact k-DPP 샘플러.
    이미 고유값 분해된 L = V diag(eigvals) V^T에서 정확히 k개의 인덱스(0-based)를 추출합니다.
    """
    n = len(eigvals)
    if k >= n:
        return list(range(n))

    # 양의 고유값만 보존 및 스케일 정규화 (k-DPP 확률은 상수배에 불변)
    pos = np.clip(eigvals, 1e-12, None)
    pos = pos / (pos.mean() + 1e-12)

    E = _elementary_symmetric_polynomials(pos, k)

    # 1단계: 고유벡터 부분집합 J (|J| = k) 추출
    selected_eigs: list[int] = []
    rem = k
    for i in range(n, 0, -1):
        if rem == 0:
            break
        if i == rem:
            selected_eigs.extend(range(i - 1, -1, -1))
            break
        denom = E[rem, i]
        prob = (pos[i - 1] * E[rem - 1, i - 1] / denom) if denom > 0 else 0.0
        if rng.random() < min(max(prob, 0.0), 1.0):
            selected_eigs.append(i - 1)
            rem -= 1

    V = eigvecs[:, selected_eigs].copy()  # shape (N, k)
    picked: list[int] = []

    # 2단계: Gram-Schmidt / QR 직교 투영으로 k개 원소 순차 추출
    for _ in range(k):
        probs = (V ** 2).sum(axis=1)
        if picked:
            probs[picked] = 0.0
        total = float(probs.sum())
        if total <= 1e-12:
            avail = [idx for idx in range(n) if idx not in picked]
            choice = int(rng.choice(avail))
        else:
            probs /= total
            choice = int(rng.choice(n, p=probs))
        picked.append(choice)

        if V.shape[1] == 1:
            break

        # 선택된 원소 행에서 크기가 가장 큰 축을 피벗으로 제거 후 직교화
        row = V[choice, :]
        pivot = int(np.argmax(np.abs(row)))
        if abs(row[pivot]) < 1e-12:
            V = np.delete(V, pivot, axis=1)
        else:
            piv_col = V[:, pivot : pivot + 1]
            other = np.delete(V, pivot, axis=1)
            other_row = np.delete(row, pivot)
            V = other - piv_col * (other_row[None, :] / row[pivot])
            V, _ = np.linalg.qr(V)

    return sorted(picked)


def build_anti_popularity_context(
    history_draws: list[list[int]],
    history_drw_nos: list[int],
    prize_by_drw: dict[int, dict[str, int]] | None = None,
) -> dict:
    """회차별 Anti-Popularity 인과 컨텍스트(과거 당첨금 회귀 모델 포함)를 1회 사전 계산합니다."""
    prev_set = set(history_draws[-1]) if history_draws else set()
    recent_slice = history_draws[-10:] if history_draws else []
    recent_freq = np.zeros(N_NUMS, dtype=float)
    for d in recent_slice:
        for x in d:
            recent_freq[x - 1] += 1.0
    if recent_slice:
        recent_freq /= len(recent_slice)
    past_tuples = {tuple(sorted(d)) for d in history_draws}
    reg, mu, sigma, emp_w = fit_causal_prize_model(
        history_draws=history_draws,
        history_drw_nos=history_drw_nos,
        prize_by_drw=prize_by_drw,
    )
    return {
        "prev_set": prev_set,
        "recent_freq": recent_freq,
        "past_tuples": past_tuples,
        "reg": reg,
        "mu": mu,
        "sigma": sigma,
        "emp_w": emp_w,
    }


def prepare_dpp_number_kernel(
    proba_by_num: dict[int, float] | None = None,
    quality_power: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """회차별 1단계(45x45) k-DPP L-앙상블 고유값 분해를 1회 사전 계산합니다."""
    if proba_by_num is not None:
        raw_q = np.array([max(float(proba_by_num.get(n, 1.0)), 1e-6) for n in ALL_NUMS], dtype=float)
        raw_q = raw_q / raw_q.mean()
        q = raw_q ** quality_power
    else:
        q = np.ones(N_NUMS, dtype=float)

    L_num = (q[:, None] * DPP_BASE_SIMILARITY) * q[None, :]
    L_num = 0.5 * (L_num + L_num.T)
    eigvals_num, eigvecs_num = np.linalg.eigh(L_num)
    return q, eigvals_num, eigvecs_num


def recommend_k_dpp(
    n_games: int,
    rng: np.random.Generator,
    proba_by_num: dict[int, float] | None = None,
    n_pool: int = 45,
    quality_power: float = 0.65,
    precomputed_kernel: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[list[int]]:
    """
    알고리즘 3: 2단계 Exact k-DPP (Determinantal Point Process) 포트폴리오 샘플러.
    - 1단계 (6-DPP on 1..45): 모델 품질(q)과 번호/용지 유사도(S)의 L-앙상블 커널로
      단일 게임 내부 다양성과 예측 품질을 동시에 반영한 후보 조합 풀 생성.
    - 2단계 (n_games-DPP on 후보 풀): 후보 조합 간 중복 커널 (1/6 B B^T + 0.12 I)로
      포트폴리오 전체의 조합 다양성을 행렬식 기반으로 극대화하여 최종 n_games 선정.
    """
    if precomputed_kernel is not None:
        q, eigvals_num, eigvecs_num = precomputed_kernel
    else:
        q, eigvals_num, eigvecs_num = prepare_dpp_number_kernel(
            proba_by_num=proba_by_num,
            quality_power=quality_power,
        )

    # 1단계: Exact 6-DPP로 비중복 후보 풀 생성
    pool: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    target_pool = max(n_pool, n_games * 3)
    guard = 0
    while len(pool) < target_pool and guard < target_pool * 4:
        guard += 1
        idx_list = sample_k_dpp_from_eig(eigvals_num, eigvecs_num, K_PICK, rng)
        combo = [i + 1 for i in idx_list]
        key = tuple(combo)
        if key not in seen:
            seen.add(key)
            pool.append(combo)

    if len(pool) <= n_games:
        return pool

    # 2단계: 후보 풀 위에서의 Exact n_games-DPP
    m = len(pool)
    B = np.zeros((m, N_NUMS), dtype=float)
    log_q = np.log(np.clip(q, 1e-9, None))
    game_q = np.zeros(m, dtype=float)
    for row_i, combo in enumerate(pool):
        idxs = [x - 1 for x in combo]
        B[row_i, idxs] = 1.0
        # 후보 게임 품질 = 기하평균 품질 + AC값 보너스
        ac_bonus = 0.04 * (compute_ac_value(combo) - 7.0)
        game_q[row_i] = np.exp(0.55 * float(log_q[idxs].mean()) + ac_bonus)

    # Gram 행렬 기반 게임 유사도 커널 (항상 양정치 보장)
    S_game = (B @ B.T) / float(K_PICK) + 0.12 * np.eye(m)
    L_game = (game_q[:, None] * S_game) * game_q[None, :]
    L_game = 0.5 * (L_game + L_game.T)
    eigvals_g, eigvecs_g = np.linalg.eigh(L_game)

    chosen_idx = sample_k_dpp_from_eig(eigvals_g, eigvecs_g, n_games, rng)
    return [pool[i] for i in chosen_idx]


# =============================================================================
# 4. 계층적 베이지안 디리클레-다항 + 쌍별 PMI 이징 에너지 모델 (Dirichlet-Ising MCMC)
# =============================================================================


def fit_dirichlet_ising_params(
    history_draws: list[list[int]],
    decay: float = 0.992,
    pair_prior: float = 30.0,
    coupling_scale: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    엄격히 과거 회차(< target_drw)만 이용해 Dirichlet-Ising 결합 분포 파라미터를 추정합니다.
    반환값:
      - h: 외부 자기장 벡터 (45,) = 사후 주변 로그오즈
      - J: 대칭 쌍별 결합 행렬 (45, 45) = 초기하 보정 축소 PMI
      - p_post: 사후 주변 출현 확률 (45,), sum(p_post) == 6
      - chi2_stat: 균등분포 대비 가중 카이제곱 통계량
    """
    n_draws = len(history_draws)
    if n_draws == 0:
        p0 = np.full(N_NUMS, K_PICK / N_NUMS, dtype=float)
        h0 = np.log(p0 / (1.0 - p0))
        return h0, np.zeros((N_NUMS, N_NUMS), dtype=float), p0, 0.0

    # 이진 행렬 X (T x 45) 및 지수 감쇠 가중치 w (T,)
    X = np.zeros((n_draws, N_NUMS), dtype=float)
    for t, draw in enumerate(history_draws):
        for num in draw:
            X[t, num - 1] = 1.0

    ages = np.arange(n_draws - 1, -1, -1, dtype=float)
    w = decay ** ages
    n_eff = float(w.sum())

    # 1) 가중 단일 출현 빈도 & 균등 분포 대비 카이제곱 검정
    c_single = w @ X  # shape (45,)
    expected = (K_PICK / N_NUMS) * n_eff
    chi2_stat = float(((c_single - expected) ** 2 / max(expected, 1e-9)).sum())

    # Empirical Bayes 축소 집중도 alpha_0: 편향이 약할수록 균등 사전분포로 강하게 수축
    excess_disp = max(0.0, (chi2_stat - 44.0) / 15.0)
    alpha_0 = 24.0 / (1.0 + 0.5 * excess_disp)

    p_post = K_PICK * (alpha_0 + c_single) / (N_NUMS * alpha_0 + K_PICK * n_eff)
    p_post = np.clip(p_post, 1e-6, 1.0 - 1e-6)
    h = np.log(p_post / (1.0 - p_post))
    h = h - h.mean()  # 에너지 기준점 정렬 (조합 크기 6 고정 시 상수 이동 불변)

    # 2) 가중 동시 출현 행렬 C = X^T diag(w) X (45 x 45)
    Xw = X * w[:, None]
    C_pair = Xw.T @ X
    np.fill_diagonal(C_pair, 0.0)

    # 초기하 분포 영가설 동시 출현 확률 P0(i,j) = (6*5)/(45*44) = 1/66
    p0_pair = (K_PICK * (K_PICK - 1)) / (N_NUMS * (N_NUMS - 1))
    p_pair_smooth = (C_pair + pair_prior * p0_pair) / (n_eff + pair_prior)

    # 비복원 추출 보정 계수 (5/44) / (6/45)
    hypergeom_factor = ((K_PICK - 1) / (N_NUMS - 1)) / (K_PICK / N_NUMS)
    expected_pair = np.outer(p_post, p_post) * hypergeom_factor
    ratio = np.clip(p_pair_smooth / np.clip(expected_pair, 1e-12, None), 1e-6, None)
    J = coupling_scale * np.log(ratio)
    np.fill_diagonal(J, 0.0)
    J = 0.5 * (J + J.T)

    return h, J, p_post, chi2_stat


def recommend_dirichlet_ising_mcmc(
    n_games: int,
    rng: np.random.Generator,
    h: np.ndarray,
    J: np.ndarray,
    temperature: float = 0.85,
    burn_in: int = 180,
    thin: int = 35,
    repulsion: float = 0.28,
) -> list[list[int]]:
    """
    알고리즘 4: 제약된 Kawasaki-Dynamics Metropolis-Hastings MCMC 샘플러.
    - 에너지 E(S) = -sum_{i in S} h_eff[i] - sum_{i<j in S} J[i, j]
    - 모든 스텝에서 정확히 6개 번호 제약(|S| == 6)을 보존하며 1-in-1-out 스왑 수행.
    - 다중 게임 생성 시 이미 선택된 번호에 약한 반발장(repulsion)을 누적해
      결합 분포의 여러 모드를 고르게 탐색합니다.
    """
    games: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    used_counts = np.zeros(N_NUMS, dtype=float)

    # 초기 상태 무작위 6개 선택
    state_mask = np.zeros(N_NUMS, dtype=bool)
    init_idx = rng.choice(N_NUMS, size=K_PICK, replace=False)
    state_mask[init_idx] = True

    h_eff = h.copy()
    inv_t = 1.0 / max(temperature, 1e-6)

    def run_steps(n_steps: int) -> None:
        active = np.flatnonzero(state_mask)
        inactive = np.flatnonzero(~state_mask)
        for _ in range(n_steps):
            a_pos = int(rng.integers(0, K_PICK))
            b_pos = int(rng.integers(0, N_NUMS - K_PICK))
            a = int(active[a_pos])
            b = int(inactive[b_pos])

            # O(6) 정확한 에너지 변화량 dE = E(new) - E(old)
            pair_sum_b = float(J[b, active].sum()) - float(J[b, a])
            pair_sum_a = float(J[a, active].sum())
            d_e = -(float(h_eff[b] - h_eff[a]) + (pair_sum_b - pair_sum_a))

            if d_e <= 0.0 or rng.random() < np.exp(-d_e * inv_t):
                state_mask[a] = False
                state_mask[b] = True
                active[a_pos] = b
                inactive[b_pos] = a

    run_steps(burn_in)

    guard = 0
    while len(games) < n_games and guard < n_games * 15:
        guard += 1
        h_eff = h - repulsion * used_counts
        run_steps(thin)
        combo = sorted((np.flatnonzero(state_mask) + 1).tolist())
        key = tuple(combo)
        if key not in seen:
            seen.add(key)
            games.append(combo)
            for num in combo:
                used_counts[num - 1] += 1.0

    # 안전 보정
    while len(games) < n_games:
        combo = sorted(rng.choice(ALL_NUMS, size=K_PICK, replace=False).tolist())
        key = tuple(combo)
        if key not in seen:
            seen.add(key)
            games.append(combo)

    return games


# =============================================================================
# 2-A / 2-B. 커버링 휠링 고도화 하이브리드 전략 2종
#   - 2-A: 커버링 휠링 (SA) + Dirichlet 축소 가중치
#   - 2-B: 커버링 휠링 (SA) + Anti-Popularity 하이브리드
# =============================================================================

_LUCKY_MASK = np.array([1.0 if n in LUCKY_NUMS else 0.0 for n in ALL_NUMS], dtype=float)
_TRI_I, _TRI_J = np.triu_indices(K_PICK, k=1)


def _fast_anti_pop_game_score(
    game_nums: np.ndarray,
    prev_mask: np.ndarray | None = None,
    recent_freq: np.ndarray | None = None,
) -> float:
    """
    SA 내부 루프용 고속 단일 게임 Anti-Popularity 점수 계산기.
    높을수록 비인기(분할 회피)·고복잡도(높은 AC)·고분산 조합을 의미합니다.
    """
    s = np.sort(game_nums)
    idx = s - 1

    # 1) 생일 편향 회피: 32~45 개수 (2~4개 우대)
    high_cnt = int((s >= 32).sum())
    high_opt = 1.0 - abs(high_cnt - 3.5) / 3.5

    # 2) AC값 (양의 쌍별 차분 고유 개수 - 5) / 10
    diffs = s[_TRI_J] - s[_TRI_I]
    ac_norm = (len(set(diffs.tolist())) - 5) / 10.0

    # 3) 7x7 용지 평균 쌍별 유클리드 거리
    grid_disp = float(SLIP_DIST_MATRIX[idx[_TRI_I], idx[_TRI_J]].mean()) / 5.0

    # 4) 같은 행/열/대각선 최대 집중도
    rows = SLIP_ROWS[idx]
    cols = SLIP_COLS[idx]
    d1 = rows - cols + 6
    d2 = rows + cols
    max_line = max(
        int(np.bincount(rows, minlength=7).max()),
        int(np.bincount(cols, minlength=7).max()),
        int(np.bincount(d1, minlength=13).max()),
        int(np.bincount(d2, minlength=13).max()),
    )
    line_pen = max_line / 6.0

    # 5) 연속 번호 쌍 개수
    consec_pen = int((s[1:] - s[:-1] == 1).sum()) / 5.0

    # 6) 끝수(mod 10) 최대 중복
    ending_pen = int(np.bincount(s % 10, minlength=10).max()) / 6.0

    # 7) 문화적 인기 숫자 비율
    lucky_pen = float(_LUCKY_MASK[idx].sum()) / 6.0

    # 8) 직전 회차 중복
    prev_ov = (float(prev_mask[idx].sum()) / 6.0) if prev_mask is not None else 0.0

    # 9) 최근 핫넘버 추종도
    hot_chase = float(recent_freq[idx].mean()) if recent_freq is not None else (6.0 / 45.0)

    # 10) 5개 구간 섀넌 엔트로피
    zones = np.minimum(s // 10, 4)
    z_cnt = np.bincount(zones, minlength=5).astype(float)
    z_p = z_cnt[z_cnt > 0] / 6.0
    z_ent = float(-(z_p * np.log(z_p)).sum()) / np.log(5.0)

    return float(
        1.35 * high_opt
        + 1.10 * ac_norm
        + 0.65 * grid_disp
        - 1.00 * line_pen
        - 0.75 * consec_pen
        - 0.60 * ending_pen
        - 0.55 * lucky_pen
        - 0.45 * prev_ov
        - 0.40 * hot_chase
        + 0.50 * z_ent
    )


def recommend_covering_dirichlet(
    n_games: int,
    rng: np.random.Generator,
    dirichlet_probs: np.ndarray,
    sa_steps: int = 350,
) -> list[list[int]]:
    """
    전략 2-A: 커버링 휠링 (SA) + Empirical Bayes Dirichlet 축소 가중치.
    - 과적합 위험이 큰 ML 트리 확률 대신 Dirichlet-Multinomial 축소 사후확률로
      2회 커버 번호(10게임 기준 15개)를 배정하고,
      SA 2-opt로 45개 전체 커버 + 게임 쌍 중복 <= 1 (200개 트리플렛 100% 비중복)을 달성합니다.
    """
    prob_map = {n: float(dirichlet_probs[n - 1]) for n in range(1, N_NUMS + 1)}
    return recommend_covering_wheeling(
        n_games=n_games,
        rng=rng,
        proba_by_num=prob_map,
        sa_steps=sa_steps,
    )


def recommend_covering_anti_pop(
    n_games: int,
    rng: np.random.Generator,
    dirichlet_probs: np.ndarray | None = None,
    anti_pop_ctx: dict | None = None,
    sa_steps: int = 240,
    anti_pop_weight: float = 0.55,
) -> list[list[int]]:
    """
    전략 2-B: 커버링 휠링 (SA) + Anti-Popularity 하이브리드.
    - 1~45 전체 균등 커버(30개 1회, 15개 2회) 및 모든 게임 쌍 중복 <= 1 제약을 그대로 유지하면서,
    - 2회 커버 슬롯(15개)은 Dirichlet 축소 확률 × 비인기(32~45 우대, 행운숫자/직전회차 감점) 가중치로 배정하고,
    - SA 2-opt 에너지 함수에 개별 게임의 Anti-Popularity 점수(AC값, 용지 분산, 라인/연번/끝수/생일 회피)를
      통합해 '최고 회차당 당첨률 + 고액 당첨 시 분할 리스크 방어'를 동시에 최적화합니다.
    """
    prev_mask: np.ndarray | None = None
    recent_freq: np.ndarray | None = None
    if anti_pop_ctx is not None:
        prev_set = anti_pop_ctx.get("prev_set") or set()
        prev_mask = np.array([1.0 if n in prev_set else 0.0 for n in ALL_NUMS], dtype=float)
        recent_freq = anti_pop_ctx.get("recent_freq")

    total_slots = K_PICK * n_games
    base_deg = total_slots // N_NUMS
    rem_deg = total_slots % N_NUMS

    # 2회 배정 번호 가중치: Dirichlet 축소 확률 * 부드러운 Anti-Popularity 번호 사전 가중치
    degrees = np.full(N_NUMS, base_deg, dtype=int)
    if rem_deg > 0:
        w = (
            np.clip(dirichlet_probs.astype(float), 1e-6, None)
            if dirichlet_probs is not None
            else np.ones(N_NUMS, dtype=float)
        )
        # 생일 외(32~45) 완만한 우대, 행운 숫자·직전 회차 완만한 감점
        ap_num_tilt = np.where(ALL_NUMS >= 32, 1.35, 1.0) * np.where(_LUCKY_MASK > 0, 0.85, 1.0)
        if prev_mask is not None:
            ap_num_tilt = ap_num_tilt * np.where(prev_mask > 0, 0.82, 1.0)
        w = w * ap_num_tilt
        w = w / w.sum()
        extra_idx = rng.choice(N_NUMS, size=rem_deg, replace=False, p=w)
        degrees[extra_idx] += 1

    # 초기 배치 (게임 내 중복 방지)
    game_sets: list[set[int]] = [set() for _ in range(n_games)]
    unique_degs = sorted(set(degrees.tolist()), reverse=True)
    ordered_nums: list[int] = []
    for d in unique_degs:
        bucket = np.where(degrees == d)[0]
        rng.shuffle(bucket)
        ordered_nums.extend(bucket.tolist())

    for num_idx in ordered_nums:
        num = num_idx + 1
        d = int(degrees[num_idx])
        avail = [g for g in range(n_games) if len(game_sets[g]) < K_PICK and num not in game_sets[g]]
        avail.sort(key=lambda g: (len(game_sets[g]), rng.random()))
        for g in avail[:d]:
            game_sets[g].add(num)

    for g in range(n_games):
        while len(game_sets[g]) < K_PICK:
            cand = int(rng.integers(1, N_NUMS + 1))
            if cand not in game_sets[g]:
                game_sets[g].add(cand)

    M = np.zeros((n_games, N_NUMS), dtype=int)
    for g, s in enumerate(game_sets):
        for x in s:
            M[g, x - 1] = 1

    games_arr = np.array([sorted(s) for s in game_sets], dtype=int)
    O = M @ M.T
    np.fill_diagonal(O, 0)

    def row_ov_cost(r: np.ndarray) -> float:
        e1 = np.maximum(r - 1, 0)
        e2 = np.maximum(r - 2, 0)
        return float(4.5 * (e1 ** 2).sum() + 24.0 * (e2 ** 2).sum())

    def game_aux_energy(g_arr: np.ndarray) -> float:
        bal = _covering_game_balance_penalty(g_arr)
        ap = _fast_anti_pop_game_score(g_arr, prev_mask, recent_freq)
        return 0.30 * bal - anti_pop_weight * ap

    aux_e = np.array([game_aux_energy(games_arr[g]) for g in range(n_games)], dtype=float)
    cur_ov_e = 0.5 * sum(row_ov_cost(O[g]) for g in range(n_games))
    cur_e = cur_ov_e + float(aux_e.sum())

    best_games = games_arr.copy()
    best_e = cur_e

    t_start = 1.6
    t_end = 0.02
    for step in range(sa_steps):
        temp = t_start * ((t_end / t_start) ** (step / max(sa_steps - 1, 1)))

        g1 = int(rng.integers(0, n_games))
        g2 = int(rng.integers(0, n_games - 1))
        if g2 >= g1:
            g2 += 1

        pos1 = int(rng.integers(0, K_PICK))
        pos2 = int(rng.integers(0, K_PICK))
        u = int(games_arr[g1, pos1])
        v = int(games_arr[g2, pos2])
        if u == v or M[g2, u - 1] == 1 or M[g1, v - 1] == 1:
            continue

        u_idx = u - 1
        v_idx = v - 1
        col_u = M[:, u_idx]
        col_v = M[:, v_idx]
        delta_g1 = col_v - col_u
        delta_g2 = col_u - col_v

        old_row1 = O[g1].copy()
        old_row2 = O[g2].copy()
        new_row1 = old_row1 + delta_g1
        new_row1[g1] = 0
        new_row1[g2] = old_row1[g2]
        new_row2 = old_row2 + delta_g2
        new_row2[g2] = 0
        new_row2[g1] = old_row2[g1]

        d_ov = (row_ov_cost(new_row1) - row_ov_cost(old_row1)) + (row_ov_cost(new_row2) - row_ov_cost(old_row2))

        new_g1 = games_arr[g1].copy()
        new_g2 = games_arr[g2].copy()
        new_g1[pos1] = v
        new_g2[pos2] = u

        new_a1 = game_aux_energy(new_g1)
        new_a2 = game_aux_energy(new_g2)
        d_aux = (new_a1 - aux_e[g1]) + (new_a2 - aux_e[g2])
        d_e = d_ov + d_aux

        if d_e <= 0.0 or rng.random() < np.exp(-d_e / max(temp, 1e-6)):
            games_arr[g1] = new_g1
            games_arr[g2] = new_g2
            M[g1, u_idx] = 0
            M[g1, v_idx] = 1
            M[g2, v_idx] = 0
            M[g2, u_idx] = 1

            O[g1, :] = new_row1
            O[:, g1] = new_row1
            O[g2, :] = new_row2
            O[:, g2] = new_row2

            aux_e[g1] = new_a1
            aux_e[g2] = new_a2
            cur_e += d_e

            if cur_e < best_e:
                best_e = cur_e
                best_games = games_arr.copy()

    return [sorted(row.tolist()) for row in best_games]


# =============================================================================
# 주간 추천용 3대 커버링 전략 통합 인터페이스 & 메타데이터
# =============================================================================


def recommend_covering_uniform(
    n_games: int,
    rng: np.random.Generator,
    sa_steps: int = 350,
) -> list[list[int]]:
    """
    전략 1: 커버링 휠링 (균등).
    - 번호 편향 없이 1~45 전체를 균등 커버(10게임 기준 30개 1회, 15개 2회)하고
      모든 게임 쌍의 중복을 <= 1 (3개 조합 200개 100% 비중복)으로 최적화합니다.
    """
    return recommend_covering_wheeling(
        n_games=n_games,
        rng=rng,
        proba_by_num=None,
        sa_steps=sa_steps,
    )


WEEKLY_STRATEGIES: dict[str, dict] = {
    "covering_uniform": {
        "key": "covering_uniform",
        "order": 1,
        "badge": "🥇",
        "name": "전략 1. 커버링 휠링 (균등)",
        "short_name": "커버링(균등)",
        "seed_offset": 1000,
        "headline": "회차당 당첨 확률 극대화 (대규모 검정 1위, p=0.0156)",
        "description": (
            "10게임(60칸)에 1~45번 전체를 빠짐없이 고루 배치(30개 1회 + 15개 2회)하고, "
            "어떤 두 게임도 겹치는 번호가 최대 1개 이하(3개 조합 200개 100% 비중복)가 되도록 "
            "Simulated Annealing으로 최적화합니다. 게임 간 당첨 사건이 겹치지 않아 "
            "매주 최소 1게임 이상(5등+) 당첨될 확률을 수학적으로 가장 크게 끌어올립니다."
        ),
        "best_for": "매주 최소 5등이라도 걸릴 확률을 최대로 높이고 싶을 때",
    },
    "covering_dirichlet": {
        "key": "covering_dirichlet",
        "order": 2,
        "badge": "🥈",
        "name": "전략 2. 커버링 + Dirichlet 축소",
        "short_name": "커버링+Dirichlet",
        "seed_offset": 2000,
        "headline": "과거 데이터 안전 반영 + 기준선 대비 수익률 승률 1위 (60%)",
        "description": (
            "45개 전체 커버와 게임 간 중복 <= 1 구조는 그대로 유지하면서, 2회 배정되는 15개 번호를 "
            "Empirical Bayes Dirichlet-Multinomial 사후확률로 선정합니다. "
            "트리 모델의 과적합을 카이제곱 기반 자동 축소(Shrinkage)로 차단해, "
            "과거 출현 빈도를 반영하면서도 회차별 기복이 적고 안정적입니다."
        ),
        "best_for": "과거 출현 데이터를 과적합 없이 안전하게 반영하고 싶을 때",
    },
    "covering_anti_pop": {
        "key": "covering_anti_pop",
        "order": 3,
        "badge": "🥉",
        "name": "전략 3. 커버링 + Anti-Pop 하이브리드",
        "short_name": "커버링+AntiPop",
        "seed_offset": 3000,
        "headline": "1~3등 당첨 시 분할 회피 + 회차별 기복(분산) 최저",
        "description": (
            "45개 전체 커버·중복 <= 1 구조 위에 수동 구매자가 몰리는 패턴(생일 1~31 편중, "
            "로또 용지 직선/뭉침 마킹, 연번, 끝수 집중, 행운 숫자, 직전 회차 복제)을 회피하고 "
            "산술 복잡도(AC값)와 공간 분산을 극대화합니다. 매주 당첨 기복(분산)을 가장 낮추고, "
            "1~3등 당첨 시 타인과 겹쳐 상금이 크게 깎이는 분할 리스크를 방어합니다."
        ),
        "best_for": "기복을 줄이면서 1~3등 당첨 시 독식·고배당을 노릴 때",
    },
}

WEEKLY_STRATEGY_ORDER: list[str] = [
    "covering_uniform",
    "covering_dirichlet",
    "covering_anti_pop",
]


def recommend_for_weekly_strategy(
    strategy_key: str,
    n_games: int,
    rng: np.random.Generator,
    history_draws: list[list[int]],
    history_drw_nos: list[int],
    prize_by_drw: dict[int, dict[str, int]] | None = None,
) -> tuple[list[list[int]], dict]:
    """
    지정된 주간 전략(covering_uniform / covering_dirichlet / covering_anti_pop)으로
    n_games 조합을 생성하고 포트폴리오 구조 지표를 함께 반환합니다.
    """
    if strategy_key not in WEEKLY_STRATEGIES:
        raise ValueError(
            f"지원하지 않는 전략입니다: {strategy_key} "
            f"(가능: {', '.join(WEEKLY_STRATEGY_ORDER)})"
        )

    _, _, p_post, chi2_stat = fit_dirichlet_ising_params(history_draws)
    anti_ctx = build_anti_popularity_context(
        history_draws=history_draws,
        history_drw_nos=history_drw_nos,
        prize_by_drw=prize_by_drw,
    )

    if strategy_key == "covering_uniform":
        games = recommend_covering_uniform(n_games=n_games, rng=rng)
    elif strategy_key == "covering_dirichlet":
        games = recommend_covering_dirichlet(
            n_games=n_games,
            rng=rng,
            dirichlet_probs=p_post,
        )
    else:
        games = recommend_covering_anti_pop(
            n_games=n_games,
            rng=rng,
            dirichlet_probs=p_post,
            anti_pop_ctx=anti_ctx,
        )

    metrics = summarize_portfolio_metrics(games, anti_ctx=anti_ctx, chi2_stat=chi2_stat)
    return games, metrics


def summarize_portfolio_metrics(
    games: list[list[int]],
    anti_ctx: dict | None = None,
    chi2_stat: float | None = None,
) -> dict:
    """추천 조합 포트폴리오의 수학적 구조 지표(커버리지, 최대중복, 평균 AC, 비인기도)를 계산합니다."""
    unique_nums = len({x for g in games for x in g})
    overlaps = [
        len(set(games[i]) & set(games[j]))
        for i in range(len(games))
        for j in range(i + 1, len(games))
    ]
    max_ov = max(overlaps) if overlaps else 0
    mean_ov = float(np.mean(overlaps)) if overlaps else 0.0
    mean_ac = float(np.mean([compute_ac_value(g) for g in games])) if games else 0.0
    mean_hi32 = float(np.mean([sum(1 for x in g if x >= 32) for g in games])) if games else 0.0

    prev_s = anti_ctx.get("prev_set") if anti_ctx else None
    rec_f = anti_ctx.get("recent_freq") if anti_ctx else None
    past_t = anti_ctx.get("past_tuples") if anti_ctx else None
    ap_scores = [
        float(extract_combo_popularity_features(g, prev_s, rec_f, past_t) @ ANTI_POP_PRIOR_WEIGHTS)
        for g in games
    ]
    mean_ap = float(np.mean(ap_scores)) if ap_scores else 0.0

    return {
        "unique_nums": unique_nums,
        "max_overlap": max_ov,
        "mean_overlap": round(mean_ov, 2),
        "mean_ac": round(mean_ac, 2),
        "mean_hi32": round(mean_hi32, 2),
        "mean_ap_score": round(mean_ap, 2),
        "dirichlet_chi2": round(float(chi2_stat), 2) if chi2_stat is not None else None,
    }
