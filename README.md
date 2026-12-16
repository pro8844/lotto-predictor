# Lotto 6/45 ML Predictor & Rolling Backtester

한국 동행복권(로또 6/45) 과거 당첨 번호(보너스 번호 포함)와 회차별 실제 1~5등 당첨금을 로컬 CSV로 증분 캐싱하고, `HistGradientBoostingClassifier` 기반 번호 예측·자동 채점·4개 전략 멀티 시드 백테스팅·텔레그램 주간 알림을 수행하는 파이썬 프로젝트입니다.

## 프로젝트 구조

```text
lotto-predictor/
├── .github/
│   └── workflows/
│       └── weekly_lotto.yml   # 매주 월요일 09:00(KST) 자동 실행 워크플로우
├── lotto_backtest.py          # CSV 증분 캐싱, 4개 전략 멀티 시드 백테스팅, 차트 생성·텔레그램 전송
├── weekly_notify.py           # 지난주 추천 자동 채점(1~5등), 누적 수익률 집계, 다음 회차 추천 및 텔레그램 알림
├── requirements.txt           # 필수 파이썬 패키지
├── .gitignore
└── README.md
```

## 주요 기능

- **로컬 CSV 3종 증분 캐싱**:
  - `lotto_history.csv`: 당첨 번호 6개 + 보너스 번호(`bnusNo`)
  - `lotto_prizes.csv`: 회차별 실제 1~5등 1게임당 당첨금액
  - `recommended_history.csv`: 주간 추천 조합, 일치 개수, 보너스 일치 여부, 등수, 실제 당첨금(`payout`)
- **4개 전략 멀티 시드 롤링 백테스팅 (`lotto_backtest.py`)**:
  - `ML + 통계 필터`, `순수 ML 확률 (필터 없음)`, `순수 통계 필터 (균등 확률)`, `완전 무작위 기준선` 성과 비교
  - 수익률 박스플롯(`charts/roi_boxplot.png`) 및 평균 등수 적중 막대그래프(`charts/avg_hits_bar.png`) 생성 및 텔레그램 `sendPhoto` 전송
- **주간 자동 채점 & 모바일 최적화 알림 (`weekly_notify.py`)**:
  - 지난주 추천 10게임의 1~5등(보너스 포함) 자동 채점 및 누적 수익률(%) 집계
  - 스마트폰 텔레그램 원터치 번호 복사(`<code>`, `<pre>`) 및 모바일/PC 동행복권 바로가기 버튼 제공

## 로컬 실행 방법

```bash
pip install -r requirements.txt

# 주간 채점 및 다음 회차 추천 실행
python weekly_notify.py

# 4개 전략 멀티 시드 롤링 백테스팅 및 차트 생성
python lotto_backtest.py
```

## GitHub Actions 자동화 설정

레포지토리 **Settings → Secrets and variables → Actions**에서 아래 2개의 Repository Secrets를 등록하면 매주 월요일 한국 시간 09:00에 자동 실행됩니다.

- `TELEGRAM_BOT_TOKEN`: `@BotFather`에서 발급받은 텔레그램 봇 토큰
- `TELEGRAM_CHAT_ID`: 알림을 받을 텔레그램 채팅방 ID

> 참고: 로또 6/45 추첨은 매주 독립 시행이므로 본 프로젝트는 데이터 파이프라인 구축, 시계열 백테스팅 및 자동화 학습·실험 목적입니다.
