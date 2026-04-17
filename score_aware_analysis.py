"""
AlgoBall — Score-Aware Market Selection Analysis
=================================================
For each match, pull ALL 3 markets (home win, draw, away win).
When a goal happens, measure which market jumped the most.
Build optimal market selection logic based on current score state.
"""

import warnings
warnings.filterwarnings("ignore")

import requests
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Optional

GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------
def get_match_events_with_all_markets(tag_ids: list[int], limit: int = 100) -> list[dict]:
    """Get match events with all 3 markets (home/draw/away) for each."""
    all_events = []
    seen_slugs = set()

    for tag_id in tag_ids:
        for offset in range(0, limit, 50):
            resp = requests.get(f"{GAMMA_API}/events", params={
                "tag_id": tag_id,
                "limit": 50,
                "offset": offset,
                "order": "volume",
                "ascending": "false",
            }, timeout=15)
            events = resp.json()
            if not events:
                break

            for e in events:
                title = e.get("title", "")
                slug = e.get("slug", "")
                # Only match events (not tournament winners)
                if ("vs." not in title and " FC" not in title) or "Winner" in title:
                    continue
                if slug in seen_slugs:
                    continue
                seen_slugs.add(slug)

                markets = e.get("markets", [])
                if len(markets) < 3:
                    continue  # Need home/draw/away

                vol = sum(float(m.get("volume", 0) or 0) for m in markets)

                # Identify which market is home/draw/away
                market_map = {}
                for m in markets:
                    q = m.get("question", "").lower()
                    cid = m.get("conditionId", "")
                    tokens = json.loads(m.get("clobTokenIds", "[]"))
                    token_yes = tokens[0] if tokens else ""

                    if "draw" in q:
                        market_map["draw"] = {"cid": cid, "token": token_yes, "question": m.get("question", "")}
                    elif len(market_map) == 0:
                        # First non-draw market = home team
                        market_map["home"] = {"cid": cid, "token": token_yes, "question": m.get("question", "")}
                    else:
                        market_map["away"] = {"cid": cid, "token": token_yes, "question": m.get("question", "")}

                if len(market_map) == 3:
                    league = "UCL" if tag_id == 100977 else "EPL"
                    all_events.append({
                        "title": title,
                        "slug": slug,
                        "league": league,
                        "volume": vol,
                        "markets": market_map,
                    })

    all_events.sort(key=lambda x: x["volume"], reverse=True)
    return all_events


def get_trades(condition_id: str, max_trades: int = 10000) -> list[dict]:
    """Pull trades for a market."""
    all_trades = []
    for offset in range(0, max_trades, 1000):
        resp = requests.get(f"{DATA_API}/trades", params={
            "market": condition_id,
            "limit": 1000,
            "offset": offset,
        }, timeout=30)
        trades = resp.json()
        if not isinstance(trades, list) or not trades:
            break
        all_trades.extend(trades)
        if len(trades) < 1000:
            break
        time.sleep(0.3)
    return all_trades


def trades_to_price_series(trades: list[dict], bucket_seconds: int = 120) -> list[dict]:
    """Convert raw trades to time-bucketed price series."""
    if not trades:
        return []

    # Find main asset (most traded token)
    asset_counts = {}
    for t in trades:
        a = t.get("asset", "")
        asset_counts[a] = asset_counts.get(a, 0) + 1
    if not asset_counts:
        return []
    main_asset = max(asset_counts, key=asset_counts.get)

    main_trades = [t for t in trades if t["asset"] == main_asset]
    if not main_trades:
        return []

    main_trades.sort(key=lambda t: t["timestamp"])
    first_ts = main_trades[0]["timestamp"]
    last_ts = main_trades[-1]["timestamp"]

    buckets = []
    current = first_ts
    while current < last_ts:
        bt = [t for t in main_trades if current <= t["timestamp"] < current + bucket_seconds]
        if bt:
            prices = [t["price"] for t in bt]
            buckets.append({
                "ts": current,
                "avg_price": np.mean(prices),
                "num_trades": len(bt),
                "volume": sum(t["size"] for t in bt),
            })
        current += bucket_seconds
    return buckets


# ---------------------------------------------------------------------------
# Goal detection and 3-market comparison
# ---------------------------------------------------------------------------
@dataclass
class GoalEvent:
    """A detected goal (price jump) with all 3 market reactions."""
    timestamp: float
    time_utc: str

    # Price before and after in each market
    home_before: float
    home_after: float
    home_jump: float      # Signed: positive = price went up

    draw_before: float
    draw_after: float
    draw_jump: float

    away_before: float
    away_after: float
    away_jump: float

    # Which market had the best opportunity
    best_market: str      # "home", "draw", or "away"
    best_jump: float      # Absolute jump of best market
    best_entry_price: float  # Price before the jump in the best market

    # Who scored (inferred from price movement)
    scorer: str           # "home" or "away" (inferred)
    inferred_score_state: str  # e.g. "trailing" → scored equalizer


def detect_goals_across_markets(
    home_series: list[dict],
    draw_series: list[dict],
    away_series: list[dict],
    jump_threshold: float = 0.05,
) -> list[GoalEvent]:
    """
    Detect goals by finding timestamps where ANY market jumps >5pp.
    Then measure the jump in ALL 3 markets at that timestamp.
    """
    goals = []

    # Build lookup: ts -> price for each market
    def build_lookup(series):
        return {b["ts"]: b["avg_price"] for b in series}

    home_prices = build_lookup(home_series)
    draw_prices = build_lookup(draw_series)
    away_prices = build_lookup(away_series)

    # Find all timestamps present in at least home + one other
    all_ts = sorted(set(home_prices.keys()) | set(draw_prices.keys()) | set(away_prices.keys()))

    # Forward-fill prices so we have values at every timestamp
    def ffill(prices_dict, timestamps):
        result = {}
        last = 0.5
        for ts in timestamps:
            if ts in prices_dict:
                last = prices_dict[ts]
            result[ts] = last
        return result

    home_ff = ffill(home_prices, all_ts)
    draw_ff = ffill(draw_prices, all_ts)
    away_ff = ffill(away_prices, all_ts)

    # Detect jumps
    seen_windows = set()

    for i in range(1, len(all_ts)):
        ts = all_ts[i]
        prev_ts = all_ts[i - 1]

        h_jump = home_ff[ts] - home_ff[prev_ts]
        d_jump = draw_ff[ts] - draw_ff[prev_ts]
        a_jump = away_ff[ts] - away_ff[prev_ts]

        max_abs_jump = max(abs(h_jump), abs(d_jump), abs(a_jump))

        if max_abs_jump >= jump_threshold:
            # Avoid double-counting: skip if within 4 minutes of a previous detection
            window_key = ts // 240
            if window_key in seen_windows:
                continue
            seen_windows.add(window_key)

            # Determine who scored based on price movements
            # If home_win goes UP → home team scored (or is benefiting)
            # If away_win goes UP → away team scored
            # If draw goes UP → trailing team scored (equalizer)
            if h_jump > 0 and h_jump >= a_jump:
                scorer = "home"
            elif a_jump > 0 and a_jump >= h_jump:
                scorer = "away"
            elif d_jump > 0:
                # Draw price went up most → equalizer
                scorer = "trailing_team"
            else:
                scorer = "unknown"

            # Find the best market to buy (biggest positive jump)
            options = {
                "home": h_jump,
                "draw": d_jump,
                "away": a_jump,
            }
            # We want the market that went UP the most (buy before, sell after)
            best_market = max(options, key=options.get)
            best_jump = options[best_market]

            if best_jump <= 0:
                # All markets went down — skip (shouldn't happen)
                continue

            entry_prices = {"home": home_ff[prev_ts], "draw": draw_ff[prev_ts], "away": away_ff[prev_ts]}

            # Infer score state
            draw_price_before = draw_ff[prev_ts]
            if draw_price_before < 0.15:
                score_state = "one_team_dominating"
            elif draw_price_before > 0.35:
                score_state = "close_game"
            else:
                score_state = "moderate_lead"

            t_str = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M")

            goals.append(GoalEvent(
                timestamp=ts,
                time_utc=t_str,
                home_before=home_ff[prev_ts],
                home_after=home_ff[ts],
                home_jump=h_jump,
                draw_before=draw_ff[prev_ts],
                draw_after=draw_ff[ts],
                draw_jump=d_jump,
                away_before=away_ff[prev_ts],
                away_after=away_ff[ts],
                away_jump=a_jump,
                best_market=best_market,
                best_jump=best_jump,
                best_entry_price=entry_prices[best_market],
                scorer=scorer,
                inferred_score_state=score_state,
            ))

    return goals


# ---------------------------------------------------------------------------
# P&L calculation
# ---------------------------------------------------------------------------
def calculate_pnl(
    goals: list[GoalEvent],
    episodes_per_match: float,
    precision: float,
    avg_nonjump_slippage: float,
    position_size: float = 100.0,
    fee_rate: float = 0.0,
    strategy: str = "score_aware",  # "score_aware" or "always_home_win"
) -> dict:
    """Calculate expected P&L for a strategy."""
    if not goals:
        return {}

    # Calculate average profit per winning trade
    win_profits = []
    for g in goals:
        if strategy == "score_aware":
            entry_p = g.best_entry_price
            jump = g.best_jump
        else:
            entry_p = g.home_before
            jump = abs(g.home_jump)

        if entry_p <= 0.01 or entry_p >= 0.99:
            continue

        shares = position_size / entry_p
        exit_p = min(entry_p + jump, 0.99)
        gross = shares * exit_p - position_size
        buy_fee = position_size * fee_rate
        sell_fee = shares * exit_p * fee_rate
        net = gross - buy_fee - sell_fee
        win_profits.append({
            "net_profit": net,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "jump": jump,
            "market": g.best_market if strategy == "score_aware" else "home",
            "roi_pct": net / position_size * 100,
        })

    if not win_profits:
        return {}

    avg_win = np.mean([w["net_profit"] for w in win_profits])
    median_win = np.median([w["net_profit"] for w in win_profits])

    # Average loss per false positive
    avg_entry = np.mean([w["entry_price"] for w in win_profits])
    shares = position_size / avg_entry
    exit_p = avg_entry - avg_nonjump_slippage
    gross_loss = position_size - shares * exit_p
    buy_fee = position_size * fee_rate
    sell_fee = shares * exit_p * fee_rate
    avg_loss = gross_loss + buy_fee + sell_fee

    ev_per_trade = precision * avg_win - (1 - precision) * avg_loss
    trades_per_match = episodes_per_match
    ev_per_match = ev_per_trade * trades_per_match

    return {
        "avg_win": avg_win,
        "median_win": median_win,
        "avg_loss": avg_loss,
        "ev_per_trade": ev_per_trade,
        "ev_per_match": ev_per_match,
        "ev_per_week_4matches": ev_per_match * 4,
        "ev_annual_40weeks": ev_per_match * 4 * 40,
        "win_profits": win_profits,
        "avg_entry_price": avg_entry,
        "avg_jump": np.mean([w["jump"] for w in win_profits]),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Score-Aware Market Selection Analysis")
    print("=" * 70)

    # Get top match events with all 3 markets
    print("\nDiscovering matches with home/draw/away markets...")
    events = get_match_events_with_all_markets([100977, 82], limit=100)
    top_events = events[:12]  # Top 12 by volume
    print(f"Found {len(events)} matches, analyzing top {len(top_events)}")

    all_goals = []
    match_details = []

    for i, event in enumerate(top_events):
        title = event["title"][:50]
        print(f"\n  [{i+1}/{len(top_events)}] {title}")
        markets = event["markets"]

        # Pull trades for all 3 markets
        trade_data = {}
        for mtype in ["home", "draw", "away"]:
            cid = markets[mtype]["cid"]
            q = markets[mtype]["question"][:40]
            trades = get_trades(cid, max_trades=5000)
            trade_data[mtype] = trades
            print(f"    {mtype:>5}: {len(trades):>5} trades | {q}")
            time.sleep(0.5)

        # Build price series for each
        home_series = trades_to_price_series(trade_data["home"])
        draw_series = trades_to_price_series(trade_data["draw"])
        away_series = trades_to_price_series(trade_data["away"])

        if not home_series or not draw_series or not away_series:
            print("    Insufficient data, skipping")
            continue

        # Detect goals
        goals = detect_goals_across_markets(home_series, draw_series, away_series)
        all_goals.extend(goals)
        print(f"    Goals detected: {len(goals)}")

        for g in goals:
            print(f"      {g.time_utc} | H:{g.home_before:.2f}→{g.home_after:.2f}({g.home_jump:+.0%}) "
                  f"D:{g.draw_before:.2f}→{g.draw_after:.2f}({g.draw_jump:+.0%}) "
                  f"A:{g.away_before:.2f}→{g.away_after:.2f}({g.away_jump:+.0%}) "
                  f"| BEST: {g.best_market} +{g.best_jump:.0%}")

        match_details.append({"title": event["title"], "goals": goals})

    # ─── REPORT ───
    print("\n" + "=" * 85)
    print("  SCORE-AWARE STRATEGY RESULTS")
    print("=" * 85)

    print(f"\n  Matches analyzed:   {len(match_details)}")
    print(f"  Total goal events:  {len(all_goals)}")

    # Compare: which market wins most often?
    best_counts = {"home": 0, "draw": 0, "away": 0}
    for g in all_goals:
        best_counts[g.best_market] += 1

    print(f"\n  Best market to buy per goal event:")
    for m, count in sorted(best_counts.items(), key=lambda x: -x[1]):
        pct = count / len(all_goals) * 100 if all_goals else 0
        print(f"    {m:>5}: {count} ({pct:.0f}%)")

    # Jump sizes: score-aware vs always-home
    score_aware_jumps = [g.best_jump for g in all_goals]
    always_home_jumps = [abs(g.home_jump) for g in all_goals]

    print(f"\n  Average jump captured:")
    print(f"    Score-aware (best market):  {np.mean(score_aware_jumps)*100:.1f}pp")
    print(f"    Always buy home-win:        {np.mean(always_home_jumps)*100:.1f}pp")
    print(f"    Improvement:                {(np.mean(score_aware_jumps) - np.mean(always_home_jumps))*100:+.1f}pp "
          f"({(np.mean(score_aware_jumps)/np.mean(always_home_jumps) - 1)*100:+.0f}%)")

    # Entry prices (score-aware tends to buy cheaper markets)
    sa_entries = [g.best_entry_price for g in all_goals]
    home_entries = [g.home_before for g in all_goals]
    print(f"\n  Average entry price:")
    print(f"    Score-aware:  ${np.mean(sa_entries):.3f} (cheaper = more shares per $100)")
    print(f"    Always home:  ${np.mean(home_entries):.3f}")

    # ─── P&L COMPARISON ───
    print(f"\n  {'═' * 80}")
    print(f"  P&L COMPARISON: $100 PER TRADE")
    print(f"  {'═' * 80}")

    precision = 0.0474  # 4.74% from 18yd box fast attack
    episodes_per_team = 10  # ~10 fast attack episodes per team per match
    avg_slippage = 0.0027  # 0.27pp

    for strategy_name, strategy in [("SCORE-AWARE (buy best market)", "score_aware"),
                                      ("ALWAYS HOME-WIN (old strategy)", "always_home_win")]:
        print(f"\n  ── {strategy_name} ──")

        for fee_name, fee_rate in [("Maker (0%)", 0.0), ("Taker (0.75%)", 0.0075)]:
            result = calculate_pnl(
                goals=all_goals,
                episodes_per_match=episodes_per_team,
                precision=precision,
                avg_nonjump_slippage=avg_slippage,
                position_size=100.0,
                fee_rate=fee_rate,
                strategy=strategy,
            )

            if not result:
                print(f"    {fee_name}: insufficient data")
                continue

            profitable = result["ev_per_trade"] > 0

            print(f"""
    {fee_name}:
      Avg win per goal:    ${result['avg_win']:.2f}  (avg entry ${result['avg_entry_price']:.2f}, avg jump {result['avg_jump']*100:.1f}pp)
      Median win:          ${result['median_win']:.2f}
      Avg loss (no goal):  ${result['avg_loss']:.2f}

      EV per trade:        ${result['ev_per_trade']:+.2f} {'✓ PROFITABLE' if profitable else '✗ LOSS'}
      EV per match:        ${result['ev_per_match']:+.2f}
      EV per week (4):     ${result['ev_per_week_4matches']:+.2f}
      EV annual (40 wks):  ${result['ev_annual_40weeks']:+.2f}""")

    # ─── PER-MATCH BREAKDOWN ───
    print(f"\n  {'═' * 80}")
    print(f"  PER-MATCH EXAMPLES (Score-Aware, Maker)")
    print(f"  {'═' * 80}")

    for md in match_details:
        if not md["goals"]:
            continue
        title = md["title"][:55]
        goals = md["goals"]

        # Show each goal event with optimal market
        total_potential = 0
        print(f"\n  {title}")
        for g in goals:
            shares = 100 / g.best_entry_price if g.best_entry_price > 0.01 else 0
            exit_p = min(g.best_entry_price + g.best_jump, 0.99)
            profit = shares * exit_p - 100
            total_potential += profit

            # Show all 3 markets
            print(f"    {g.time_utc} | "
                  f"H:{g.home_jump:+6.1%} D:{g.draw_jump:+6.1%} A:{g.away_jump:+6.1%} | "
                  f"BUY {g.best_market.upper():>5} @ ${g.best_entry_price:.2f} → ${exit_p:.2f} "
                  f"= ${profit:+.2f}")

        false_positive_cost = (episodes_per_team - len(goals)) * 0.54  # ~$0.54 per false positive (maker)
        net = total_potential - false_positive_cost
        print(f"    Total goal profit: ${total_potential:+.2f} | "
              f"False positive cost (~{episodes_per_team - len(goals)} × $0.54): -${false_positive_cost:.2f} | "
              f"NET: ${net:+.2f}")

    # Save data
    rows = []
    for g in all_goals:
        rows.append({
            "timestamp": g.timestamp,
            "time_utc": g.time_utc,
            "home_before": g.home_before, "home_after": g.home_after, "home_jump": g.home_jump,
            "draw_before": g.draw_before, "draw_after": g.draw_after, "draw_jump": g.draw_jump,
            "away_before": g.away_before, "away_after": g.away_after, "away_jump": g.away_jump,
            "best_market": g.best_market, "best_jump": g.best_jump,
            "best_entry_price": g.best_entry_price, "scorer": g.scorer,
        })
    pd.DataFrame(rows).to_csv("score_aware_goals.csv", index=False)
    print(f"\n\nGoal data saved to: score_aware_goals.csv")

    print("\n" + "=" * 85)
