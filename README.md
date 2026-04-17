# AlgoBall

**Event-driven trading bot for Polymarket football markets.** Detects goals in real time via the Polymarket Sports WebSocket and captures the short-term price jump on the optimal market (home-win / draw / away-win) based on the new score.

> Currently **dry-run only** — order placement is simulated at mid-market. See [Open Questions](#open-questions) for what's required before live trading.

---

## What it does

The bot does **not** predict match winners. It captures short-term price movements caused by goals:

```
Polymarket Sports WebSocket (push-based score updates)
            │
            ▼
     Goal detection
            │
            ▼
   Score-aware strategy
   ├─ Equalizer        → buy DRAW    (biggest jumps)
   ├─ Lead extension   → buy that team's WIN
   └─ Deadlock break   → buy that team's WIN
            │
            ▼
  Polymarket CLOB taker order  →  hold 30s  →  SELL
            │
            ▼
        Cutoff at minute 88 (no resolution risk)
```

## Key results

**Live 6-hour dry-run** (7 simultaneous Copa Libertadores / Sudamericana matches, $100 positions):
- 8 goals detected, 7 traded, 1 correctly skipped (past 88' cutoff)
- **+$20.91 net** (3.0% ROI in 6 hours)
- 100% goal detection, score-aware strategy fired correctly on every goal type

**Historical backtest** (StatsBomb events + real Polymarket trade data, 15 UCL matches, 62 goals):
- Avg price jump on best market: **14.9pp** (vs 6.2pp for naive "always team-win") — **+139% edge capture**
- 58% of goals produced a jump >10pp, 21% produced >20pp
- Largest single observed jump: 69.9pp

**30-second hold** beat 2-min, 5-min, hold-until-next-goal, and hybrid stop-loss across all backtests.

## Score-aware market selection

For every detected goal, pick the market with the biggest expected jump:

| Score before | Scoring side | New score | Market bought | Reason |
|---|---|---|---|---|
| 0-0 | Home | 1-0 | HOME_WIN | Home breaks deadlock |
| 1-0 | Away | 1-1 | DRAW | Equalizer (biggest jump) |
| 1-0 | Home | 2-0 | HOME_WIN | Home extends lead |
| 2-0 | Away | 2-1 | DRAW | Trailing team pulls back |
| 1-1 | Home | 2-1 | HOME_WIN | Home takes lead from tie |
| 2-1 | Away | 2-2 | DRAW | Equalizer again |

Full truth table in `bot/strategy.py` (14/14 unit tests pass).

## Repo layout

```
AlgoBall/
├── bot/
│   ├── config.py                    Settings, env vars, logging
│   ├── polymarket_client.py         Market discovery, WebSocket, CLOB orders
│   ├── strategy.py                  Score-aware market selection + tests
│   ├── goal_chaser.py               Single-match orchestrator
│   └── multi_match_runner.py        Multi-match orchestrator (one WS, N matches)
├── backtest_engine.py               StatsBomb event analysis
├── ball_in_box_analysis.py          Ball-in-box episode detection
├── zone_analysis.py                 Multi-distance attack-zone analysis
├── exit_strategy_analysis.py        30s / 2min / 5min / hold-til-goal comparison
├── flip_strategy_analysis.py        Flip-bet on opposite-team box entry
├── polymarket_analysis.py           Per-trade Polymarket price-impact analysis
├── score_aware_analysis.py          Score-aware vs always-team-win
├── isports_discovery.py             iSports API endpoint probing
├── PROJECT.md                       Full research notes, findings, P&L analysis
└── README.md                        This file
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install websocket-client requests pandas numpy statsbombpy
cp .env.example .env   # fill in credentials if running the bot
```

### Run a backtest
Each `*_analysis.py` script is standalone and writes its own CSV + report:
```bash
python score_aware_analysis.py   # regenerates score_aware_goals.csv + report
python polymarket_analysis.py    # regenerates polymarket_trades.csv + report
```

### Run the bot (dry-run)
```bash
python -m bot.multi_match_runner          # monitor all live matches
python -m bot.goal_chaser --match <id>    # single match
```

Live mode is blocked at the CLI until real CLOB order execution is wired up.

## Tech stack

- **Python 3.14**
- `websocket-client` — Polymarket Sports WebSocket
- `requests` — Gamma API, CLOB API, Data API
- `pandas` + `numpy` — backtest analysis
- `statsbombpy` — historical event data (x/y coordinates, sub-second timestamps)

## Engineering highlights

- **Switched from REST polling to WebSocket** for score updates (push-based, instant, single connection for N matches)
- **Thread-safe position management** — position list + `threading.Lock` supports multiple goals within the 30s hold window
- **VAR-reversal handling** — score decrease fires `on_var_reversal`, closes all open positions
- **Stoppage-time parsing** — `parse_elapsed("90+4:33") → 94`
- **Silent-exception hardening** — full tracebacks around WebSocket callbacks (websocket-client's thread was swallowing exceptions)
- **Score seeding on connect** — first message seeds state silently to avoid a false 0-0 → live "goal" on startup

## Data notes

Large generated artefacts (`*.csv`, `bot/logs/*`, backtest reports) are **not** committed — regenerate them by running the relevant analysis script. StatsBomb open data is fetched on demand via `statsbombpy`.

## Open Questions

Blocking items for real-money operation (detailed in `PROJECT.md`):

1. **Live order execution** — `py-clob-client` integration (BLOCKER).
2. **Limit-order / maker support** — 0% fee tier; current 1.5% round-trip taker fees eat small-jump edge.
3. **Faster score feed (Goalserve)** — measured 5–60s lag on Polymarket WS vs sharp money; Goalserve gives sub-second push for $500/mo and pays for itself ~70× on a single UCL-tier goal.
4. **Edge-monitoring dashboard** — track signal vs outcome; sharp money will compress the edge over time.

## License

Personal research project — code released for portfolio review. Not investment advice.
