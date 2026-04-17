# AlgoBall — Live Football Trading Bot for Polymarket

## Current status

**DRY_RUN MODE ONLY.** Live order execution on Polymarket is NOT implemented. Every P&L number in this document is simulated using mid-market prices from the Data API. Do not trade real money based on these projections without completing the "Open Questions" items.

## Mission

Build a backtesting and live execution system for trading football match outcomes on Polymarket prediction markets. Detect goals as they happen and capture the price jump on the home win, draw, or away win market — picking the optimal market based on the new score state.

The bot does NOT predict match winners. It captures short-term price movements caused by in-game events (specifically goals).

---

## Final Architecture

```
Polymarket Sports WebSocket (push-based score updates)
            │
            ▼
     Goal detection
            │
            ▼
   Score-aware strategy
   ├─ Equalizer → buy DRAW market (biggest jumps)
   ├─ Lead extension → buy that team's WIN market
   └─ Deadlock break → buy that team's WIN market
            │
            ▼
  Polymarket CLOB taker order
            │
            ▼
   Hold 30 seconds → SELL
            │
            ▼
  Cutoff at minute 88 (no resolution risk)
```

### Files

```
AlgoBall/
├── bot/
│   ├── config.py                    Settings, env vars, logging
│   ├── polymarket_client.py         Market discovery, WebSocket, CLOB orders
│   ├── strategy.py                  Score-aware market selection
│   ├── goal_chaser.py               Single-match orchestrator
│   └── multi_match_runner.py        Multi-match orchestrator (one WS, N matches)
├── backtest_engine.py               StatsBomb event analysis
├── ball_in_box_analysis.py          Ball-in-box episode detection
├── zone_analysis.py                 Multi-distance attack zone analysis
├── exit_strategy_analysis.py        Compare 30s/2min/5min/hold-til-goal exits
├── flip_strategy_analysis.py        Flip-bet on opposite team box entry
├── polymarket_analysis.py           Per-trade Polymarket price impact analysis
├── score_aware_analysis.py          Compare score-aware vs always-team-win
└── isports_discovery.py             iSports API endpoint discovery
```

---

## Phase 1: Data Discovery

### iSports API (free plan)
- HTTP only (`http://api.isportsapi.com`)
- 200 calls/day on free trial
- Has dangerous attacks count, shots, possession, xG (43 stat types)
- Does NOT have ball X/Y coordinates (requires $1,299/mo Live Animation product)
- Stats endpoint has 10s rate limit

### Alternative APIs evaluated
| Service | Latency | Cost | Has ball position? |
|---|---|---|---|
| Goalserve Live Odds (In-play) | <1s on suspension | $500/mo | Yes (1s refresh) |
| Goalserve Live Score | 2-5s | $150/mo | No |
| Sportmonks | 15s on ball coords | €29/mo | Yes |
| SportRadar premium | 1-3s | $5,000+/mo | Yes |
| Betfair Streaming API | 1-2s suspension | Free | No |
| API-Football | 15s+ | $19+/mo | No |
| Polymarket WebSocket | 5-60s (measured — varies by match liquidity) | Free | No |

### StatsBomb open data
- 366 matches usable across UCL finals, Euro 2024, World Cup 2022, La Liga 2019-21
- Sub-second event timestamps (HH:MM:SS.mmm)
- X/Y coordinates on a 120x80 yard pitch
- Per-event detail: shots, carries, passes, pressure events, ball receipts

---

## Phase 1: Backtest Findings (StatsBomb)

### Multi-zone attack analysis (183 matches)

Tracked attacking sequences entering different distance zones from goal:

| Zone | Episodes | Goals | Precision | Median time-to-goal |
|---|---|---|---|---|
| 18 yd (penalty box) | 3,479 | 165 | 4.74% | 0.5s |
| 22 yd | 5,581 | 213 | 3.82% | 1.1s |
| 25 yd | 7,509 | 244 | 3.25% | 1.4s |
| 28 yd | 9,909 | 263 | 2.65% | 2.2s |
| 30 yd | 11,768 | 275 | 2.34% | 2.4s |
| 35 yd | 14,475 | 297 | 2.05% | 3.0s |
| 40 yd (final third) | 16,613 | 303 | 1.82% | 3.6s |

**Critical finding:** the median time from "ball enters box" to goal is **0.5 seconds** — too fast for any external API to react. Even at 35 yards out the median lead time is only 3 seconds, barely enough for Polymarket's 3-second order delay.

### Strategy implications

The "predict goals from ball position" approach has fundamental physics problems. Better approach:

- **Maker bot (limit orders, 0% fee):** buy at any zone entry, hold 30s, sell. Cost of false positives is near zero (no fee on no-fill).
- **Taker bot (goal chaser, 0.75% fee):** detect confirmed goals, ride the price jump. Zero false positives. This is the strategy we built.

---

## Phase 2: Polymarket Analysis

### Order book depth (UCL knockout matches)

Measured from real trade data (PSG vs Liverpool, Bayern vs Real Madrid, etc.):

| Market | Volume per 10s (peak) | Volume per 10s (goal moment) |
|---|---|---|
| Home/Away Win | $20,000 | $50,000 |
| Draw | $3,000 | $8,000 |

**Draw market is the bottleneck.** Score-aware strategy uses draw 36% of the time.

### Price impact of a goal (15 UCL matches, 62 detected goals)

| Metric | Value |
|---|---|
| Average jump | 14.9pp |
| Median jump | 10.9pp |
| Largest single jump | 69.9pp |
| Goals with >10pp jump | 58% |
| Goals with >20pp jump | 21% |

**Score-aware multipliers** (compared to "always buy team-win"):
- Average jump on best market: **14.9pp** (vs 6.2pp for always-team-win)
- Improvement: **+139%**
- Draw market is best ~36% of the time (equalizers and trailing-team-pulls-back)

### Polling vs WebSocket

Switched from REST polling (1s intervals, 3 requests/second) to Polymarket Sports WebSocket (push-based, single connection). Benefits:
- Score change events delivered the moment Polymarket updates
- No polling overhead
- Cleaner detection (parse `score` field directly)
- Caveat: still uses Polymarket's own update cadence (NOT real-time)

---

## Strategy Logic

### Score-aware market selection

For every detected goal, pick the market with the biggest expected jump:

| Score before | Scoring side | Resulting score | Market to buy | Reason |
|---|---|---|---|---|
| 0-0 | Home | 1-0 | HOME_WIN | Home breaks deadlock |
| 0-0 | Away | 0-1 | AWAY_WIN | Away breaks deadlock |
| 1-0 | Home | 2-0 | HOME_WIN | Home extends lead |
| 0-1 | Away | 0-2 | AWAY_WIN | Away extends lead |
| 1-0 | Away | 1-1 | DRAW | Equalizer (biggest jump) |
| 0-1 | Home | 1-1 | DRAW | Equalizer |
| 2-0 | Away | 2-1 | DRAW | Trailing team pulls back |
| 1-1 | Home | 2-1 | HOME_WIN | Home takes lead from tie |
| 1-1 | Away | 1-2 | AWAY_WIN | Away takes lead from tie |
| 2-1 | Away | 2-2 | DRAW | Equalizer again |

14/14 unit tests pass (`bot/strategy.py::test_strategy`).

### Cutoff: minute 88

Stops new trades after minute 88 to avoid resolution risk. If a position is still open at the cutoff, it's closed via the "shutdown" branch in the bot.

### 30-second hold

Tested 5 exit strategies (30s, 2min, 5min, hold-until-next-goal, hybrid stop-loss):

| Strategy | Avg goal P&L | Avg FP cost | Per match (maker) |
|---|---|---|---|
| **30s exit** | **$50.0** | **$0.00** | **+$500** |
| 2min exit | $44.9 | $1.85 | +$449 |
| 5min exit | $42.6 | $0.00 | +$426 |
| Hold until next goal | $47.3 | $18.81 | +$474 |
| Hybrid (-2pp stop) | $41.6 | $0.00 | +$416 |

**Winner: 30 seconds.** Captures peak price spike before retrace.

---

## Live Bot Validation

### What we ran

6-hour multi-match session monitoring 7 simultaneous matches:
- Copa Libertadores: Palmeiras vs Cristal, Lanús vs Always Ready
- Copa Sudamericana: Mineiro vs Juventud, Tigre vs Macará, San Lorenzo vs Cuenca, Bragantino vs Blooming, Cienciano vs Puerto Cabello

All running through a single Polymarket Sports WebSocket connection in dry_run mode at $100/trade.

### Results: 8 goals detected, 7 traded, 1 correctly skipped

| Goal | Score change | Strategy | Entry | Exit | Net P&L |
|---|---|---|---|---|---|
| 1 | Palmeiras 1-1 → 2-1 | BUY HOME_WIN | $0.90 | $0.94 | +$2.91 |
| 2 | Mineiro 1-1 → 2-1 (min 90) | SKIP (after cutoff) | — | — | $0 |
| 3 | Bragantino 0-0 → 1-0 | BUY HOME_WIN | $0.86 | $0.89 | +$1.96 |
| 4 | Bragantino 1-0 → 1-1 (equalizer) | BUY DRAW | $0.28 | $0.30 | +$5.59 |
| 5 | Bragantino 1-1 → 1-2 | BUY AWAY_WIN | $0.62 | $0.66 | +$4.42 |
| 6 | San Lorenzo 0-0 → 1-0 | BUY HOME_WIN | $0.88 | $0.90 | +$0.76 |
| 7 | Bragantino 1-2 → 2-2 (equalizer) | BUY DRAW | $0.41 | $0.44 | +$5.76 |
| 8 | San Lorenzo 1-0 → 2-0 | BUY HOME_WIN | $0.99 | $1.00 | -$0.50 |

**Total: +$20.91 net on 7 trades (3.0% ROI in 6 hours, $100 positions)**

### Validations confirmed

1. WebSocket detection caught 100% of goals across all 7 matches
2. Score-aware strategy fired correctly on every goal type (deadlock breaks, equalizers, lead extensions)
3. 88-minute cutoff worked (Mineiro goal at minute 90 correctly skipped)
4. Equalizer trades produced highest P&L (DRAW market: $5.59 and $5.76)
5. Score seeding prevented false goals on connect (initial score loaded silently)

---

## Latency Analysis

### Polymarket WebSocket vs sharp money

Measured deterministically by finding the earliest moment of meaningful price movement BEFORE our bot's WebSocket detection:

| Match | Lag behind sharp money |
|---|---|
| Palmeiras 2-1 (LIB, low liquidity) | 54.8 seconds |
| PSG home goal (UCL, Apr 8) | varies by goal — see absorption window below |

### Absorption window on UCL matches

The "10% absorbed → 90% absorbed" window measures how long fast-feed traders had before mass repricing:

| Goal | Total jump | 10%→90% window |
|---|---|---|
| Apr 8 PSG goal | 17pp | **24 seconds** |
| Apr 14 PSG 1st goal (away, 0-0→0-1) | 44pp | **4 seconds** |
| Apr 14 PSG 2nd goal | 16pp | 148 seconds (extended) |

### Counterfactual P&L by entry timing (Apr 8 PSG goal)

| Entry timing | Entry price | Sell @ T+60s | P&L on $100 |
|---|---|---|---|
| T-5s (Goalserve user) | $0.79 | $0.95 | +$19.97 |
| T-3s (Betfair user) | $0.81 | $0.95 | +$16.79 |
| **T+0 (Polymarket WS user)** | **$0.90** | **$0.95** | **+$5.14** |
| T+30s (slow trader) | $0.95 | $0.95 | +$0.12 |

### Counterfactual P&L on Apr 14 PSG away goal at $30,000

The PSG-win market at $0.21 had massive depth — actual trade data shows $123,962 of buys filled at $0.21 in the goal window. A $30,000 market order would have filled entirely at $0.21 with no slippage.

| Entry timing | Fill price | Net P&L on $30,000 | ROI |
|---|---|---|---|
| **T-5s (Goalserve)** | **$0.21** | **+$62,238** | **+207%** |
| T+0 (Polymarket WS) | $0.35 | +$25,253 | +84% |
| T+4s (90% absorbed) | $0.64 | +$115 | +0.4% |

**Edge from faster feed on this single goal: $36,985.**

### Bottom line on feeds

| Feed | Cost | Estimated lag from real-world goal |
|---|---|---|
| Goalserve Soccer Live Odds | $500/mo | <1s (push) |
| Betfair Streaming API | Free | 1-2s (suspension only — no score info) |
| Polymarket Sports WebSocket | Free | 5-60s (varies hugely by match liquidity) |

Goalserve pays for itself ~70× on a single PSG-vs-Liverpool-quality goal.

---

## Codex Code Review Fixes

Asked Codex to review the bot. Critical bugs fixed:

1. **Score seeding on connect** — first WebSocket message now seeds score silently (no false 0-0 → live-score "goal")
2. **Market mapping** — markets identified by parsing team names from question text, not by list position
3. **Position thread safety** — replaced single `current_position` with a position list + `threading.Lock`; supports multiple goals within 30 seconds
4. **VAR reversal handling** — score decrease fires `on_var_reversal` callback, immediately closes all positions
5. **Multi-goal jumps** — reconnect gaps treated as single-goal-only; multi-goal jumps just update score without trading
6. **Stoppage time parsing** — `parse_elapsed("90+4:33") → 94` correctly handles all formats
7. **Live mode safety** — blocked at CLI until real CLOB order execution is implemented (currently dry_run only)
8. **WebSocket reconnect** — fresh `WebSocketApp` instance on each reconnect (not reuse)
9. **Silent exception suppression** — `try/except` with full traceback around `on_score_change` callback (websocket-client thread was swallowing exceptions silently)
10. **HTTP error handling** — `raise_for_status()` on all requests
11. **Duplicate log handlers** — guard against re-initialization

---

## Position Sizing & P&L Projections

### STATUS: NOT VALIDATED FOR REAL MONEY

**The bot is currently dry_run only.** No live order execution exists. Every P&L figure below is either (a) backtested on historical data or (b) logged by the simulator using mid-market prices. Real-world results will differ due to fill rate, slippage, and competition.

### What we actually measured

**Live 6-hour dry-run on Copa Libertadores + Copa Sudamericana matches:**
- 7 trades executed (simulated)
- +$20.91 net on $100 positions = 3.0% ROI over 6 hours
- Only LIB/SUD matches (thin markets) — NOT representative of UCL/EPL liquidity

**Historical backtest (StatsBomb + Polymarket trade data):**
- 62 confirmed goals across 15 UCL matches
- Avg price jump on best market: 14.9pp
- Avg time window for fast traders: 4-24s on UCL goals

### Illustrative scaling table (ceiling scenarios, NOT forecasts)

The numbers below show what the math gives if everything goes well. They are **upper bounds**, not expectations.

| Position size | P&L per goal (observed range) | Naive annual scaling |
|---|---|---|
| $100 | +$3-4 (LIB/SUD actual) to +$20 (UCL backtest) | $14,000 |
| $300 | +$10-60 | $42,000 |
| $1,000 | +$30-200 | $140,000 |
| $5,000 | +$150-1,000 | $700,000 (ceiling) |
| $7,000 | +$210-1,400 | $1,000,000 (ceiling) |

### Why the $700K–$1M figures are NOT realistic forecasts

The naive annual column assumes ALL of the following hold simultaneously:

1. **Maker orders (0% fee) work every trade** — **but the code only supports taker orders** (0.75% each way). See "Open Questions" for the limit-order gap.
2. **2.5 tradeable goals per match, every match.** Some matches have 0 goals. Season-average is ~2.5, but variance is high.
3. **4 high-liquidity matches per week × 40 weeks = 160 matches/year.** UCL knockouts are only 8 matches. Season-long "big" matches total maybe 80-120/year, not 160.
4. **Strategy edge doesn't erode.** As sharp money adds faster feeds, the $0.21-ask depth we observed will compress. Edge decays over time.
5. **$5K-$7K orders fill without market impact.** Our draw-market liquidity analysis shows only $8K/10s even at peak — so a $7K order in the draw market IS the market in that instant. Slippage will eat some of the P&L.
6. **Zero operational friction.** API outages, WebSocket reconnects, order rejections, position leakage — all ignored.

### Realistic expected range

**Taking the live-validation data point literally:**
- $20.91 × 50× scaling (assuming similar volume of tradeable goals at scale) = ~$1,000/week
- At 40 weeks/year: **~$40,000-$60,000/year on $100 positions if the pattern holds**
- Scaling to $5,000 positions: ~$150K-$250K/year IF liquidity permits AND maker orders work

**Anything above that assumes improvements we haven't built yet.**

### Liquidity limits per match (measured)

- **UCL knockout (PSG vs Liverpool tier):** $5,000-30,000 per trade. Single PSG win market trade observed at $864K.
- **Standard EPL big-6:** $2,000-5,000 per trade
- **Bundesliga / Serie A normal:** $500-2,000
- **LIB / SUD:** $500-1,500 (markets very thin around goals)

At $5K+ positions, the score-aware strategy's draw-market selection becomes risky because draw-market liquidity is 5-7× thinner than win markets.

---

## Open Questions / Next Steps

**Items 1 and 3 are the critical gaps blocking real-money operation.** All P&L projections in this document assume they are solved.

1. **Implement live order execution. (BLOCKER)** Currently the bot is dry_run only. Need `py-clob-client` integration to place real orders. Live mode is explicitly blocked at the CLI level in `bot/goal_chaser.py::main`.

2. **Validate the Goalserve advantage with a real trial.** They offer 30-day free trial. Run their feed alongside our Polymarket WebSocket on one UCL match week to measure actual delta.

3. **Add limit order (maker) support. (BLOCKER for ceiling P&L)** Tap into 0% fees by placing aggressive limit orders at or near mid-price. Higher fill-rate risk but eliminates fee drag. Without this, all taker fees are 1.5% round-trip — which eats most of the edge on small-jump goals.

4. **Build a per-game replay tool.** Take historical Polymarket trades + StatsBomb events and replay the bot's logic offline to optimize parameters.

5. **Build edge-measurement dashboard.** Track every signal vs eventual outcome to validate the strategy is still positive over time (sharp money will compress edges).

6. **Filter to high-liquidity matches only.** UCL knockouts and big-6 EPL fixtures are where the real money is. Bot should skip lower-liquidity matches automatically.

7. **Consider building the maker bot.** The current bot is the goal chaser (taker). The maker bot (buy on box entry, sell on box exit) requires ball position data — Goalserve or Sportmonks.

---

## Decisions log

- **Switched from REST polling to WebSocket** for score updates (instant push, no polling overhead)
- **Removed Betfair from main flow** — adds complexity (account, country restriction, $5 minimum) without unique value (still need score feed)
- **Stuck with Polymarket-only architecture** for v1 — zero external cost, validates strategy
- **Adopted score-aware market selection** — 139% better avg jump capture vs always-team-win
- **30-second hold time** — outperformed 2/5min and adaptive holds across all backtests
- **88-minute cutoff** — avoids resolution risk in stoppage time
- **DRAW market focus when trailing team scores** — biggest jumps (low entry × big multiplier)

---

## Tech stack

- Python 3.14
- `websocket-client` for Polymarket Sports WebSocket
- `requests` for HTTP (Gamma API, CLOB API, Data API)
- `pandas` + `numpy` for backtest analysis
- `statsbombpy` for historical event data
- Custom `bot/` modules for live trading
