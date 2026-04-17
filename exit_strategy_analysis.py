"""
AlgoBall — Exit Strategy Comparison
====================================
Using real Polymarket per-trade data, simulate different exit strategies
for false positives (ball enters box but no goal).

Strategies:
  A) Sell after 30 seconds
  B) Sell after 2 minutes
  C) Sell after 5 minutes
  D) Hold until next goal event (by EITHER team) — if opponent scores, exit at loss
  E) Hybrid: hold through multiple attacks, sell only when price drops >2pp from entry

For each strategy we measure:
  - Cost per false positive trade (slippage + fees)
  - Number of round-trip trades per match
  - Net P&L including both winners and losers
"""

import warnings
warnings.filterwarnings("ignore")

import requests
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Optional

GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com"

# ---------------------------------------------------------------------------
# Fetch trade data (reuse from previous scripts)
# ---------------------------------------------------------------------------
def get_match_events(tag_ids: list[int], limit: int = 100) -> list[dict]:
    all_events = []
    seen = set()
    for tag_id in tag_ids:
        for offset in range(0, limit, 50):
            resp = requests.get(f"{GAMMA_API}/events", params={
                "tag_id": tag_id, "limit": 50, "offset": offset,
                "order": "volume", "ascending": "false",
            }, timeout=15)
            events = resp.json()
            if not events:
                break
            for e in events:
                title = e.get("title", "")
                slug = e.get("slug", "")
                if ("vs." not in title and " FC" not in title) or "Winner" in title:
                    continue
                if slug in seen:
                    continue
                seen.add(slug)
                markets = e.get("markets", [])
                if len(markets) < 3:
                    continue
                vol = sum(float(m.get("volume", 0) or 0) for m in markets)

                market_map = {}
                for m in markets:
                    q = m.get("question", "").lower()
                    cid = m.get("conditionId", "")
                    tokens = json.loads(m.get("clobTokenIds", "[]"))
                    token_yes = tokens[0] if tokens else ""
                    if "draw" in q:
                        market_map["draw"] = {"cid": cid, "token": token_yes, "q": m.get("question", "")}
                    elif "home" not in market_map:
                        market_map["home"] = {"cid": cid, "token": token_yes, "q": m.get("question", "")}
                    else:
                        market_map["away"] = {"cid": cid, "token": token_yes, "q": m.get("question", "")}

                if len(market_map) == 3:
                    league = "UCL" if tag_id == 100977 else "EPL"
                    all_events.append({"title": title, "slug": slug, "league": league,
                                       "volume": vol, "markets": market_map})
    all_events.sort(key=lambda x: x["volume"], reverse=True)
    return all_events


def get_trades(condition_id: str, max_trades: int = 10000) -> list[dict]:
    all_trades = []
    for offset in range(0, max_trades, 1000):
        resp = requests.get(f"{DATA_API}/trades", params={
            "market": condition_id, "limit": 1000, "offset": offset}, timeout=30)
        trades = resp.json()
        if not isinstance(trades, list) or not trades:
            break
        all_trades.extend(trades)
        if len(trades) < 1000:
            break
        time.sleep(0.3)
    return all_trades


# ---------------------------------------------------------------------------
# Build a per-second price interpolation from trades
# ---------------------------------------------------------------------------
def build_price_timeline(trades: list[dict], bucket_seconds: int = 10) -> dict:
    """
    Build a second-level price timeline from raw trades.
    Returns dict: timestamp_bucket -> avg_price
    """
    if not trades:
        return {}

    # Find main asset
    asset_counts = {}
    for t in trades:
        a = t.get("asset", "")
        asset_counts[a] = asset_counts.get(a, 0) + 1
    if not asset_counts:
        return {}
    main_asset = max(asset_counts, key=asset_counts.get)
    main_trades = sorted(
        [t for t in trades if t["asset"] == main_asset],
        key=lambda t: t["timestamp"]
    )
    if not main_trades:
        return {}

    # Bucket trades
    timeline = {}
    for t in main_trades:
        bucket = (t["timestamp"] // bucket_seconds) * bucket_seconds
        if bucket not in timeline:
            timeline[bucket] = []
        timeline[bucket].append(t["price"])

    # Average per bucket
    result = {}
    for ts, prices in timeline.items():
        result[ts] = np.mean(prices)

    return result


def get_price_at(timeline: dict, ts: float, bucket_seconds: int = 10) -> Optional[float]:
    """Get the price at a given timestamp, using nearest available bucket."""
    bucket = (int(ts) // bucket_seconds) * bucket_seconds

    # Try exact bucket first
    if bucket in timeline:
        return timeline[bucket]

    # Look forward and backward up to 5 minutes
    for offset in range(bucket_seconds, 300, bucket_seconds):
        if bucket + offset in timeline:
            return timeline[bucket + offset]
        if bucket - offset in timeline:
            return timeline[bucket - offset]

    return None


# ---------------------------------------------------------------------------
# Detect goal events (price jumps >5pp in any market within 4-min window)
# ---------------------------------------------------------------------------
def detect_goals(timelines: dict, bucket_seconds: int = 10, jump_threshold: float = 0.05):
    """
    Detect goal events from 3 market timelines.
    Returns list of dicts with timestamp and price changes in each market.
    """
    # Merge all timestamps
    all_ts = sorted(set().union(*[set(tl.keys()) for tl in timelines.values()]))

    # Forward-fill each timeline
    def ffill(tl):
        result = {}
        last = 0.5
        for ts in all_ts:
            if ts in tl:
                last = tl[ts]
            result[ts] = last
        return result

    filled = {m: ffill(tl) for m, tl in timelines.items()}
    goals = []
    seen_windows = set()

    # Use 2-minute comparison window (12 buckets of 10s)
    compare_gap = 120 // bucket_seconds

    for i in range(compare_gap, len(all_ts)):
        ts = all_ts[i]
        prev_ts = all_ts[i - compare_gap]

        jumps = {}
        for m in ["home", "draw", "away"]:
            jumps[m] = filled[m][ts] - filled[m][prev_ts]

        max_jump = max(abs(j) for j in jumps.values())
        if max_jump >= jump_threshold:
            window_key = ts // 240
            if window_key in seen_windows:
                continue
            seen_windows.add(window_key)

            # Best market = biggest positive jump
            best_market = max(jumps, key=jumps.get)
            if jumps[best_market] <= 0:
                continue

            goals.append({
                "timestamp": ts,
                "time_utc": datetime.fromtimestamp(ts, timezone.utc).strftime("%H:%M:%S"),
                "home_jump": jumps["home"],
                "draw_jump": jumps["draw"],
                "away_jump": jumps["away"],
                "best_market": best_market,
                "best_jump": jumps[best_market],
                "best_price_before": filled[best_market][prev_ts],
                "best_price_after": filled[best_market][ts],
            })

    return goals, filled


# ---------------------------------------------------------------------------
# Exit strategy simulation
# ---------------------------------------------------------------------------
@dataclass
class TradeResult:
    entry_ts: float
    entry_price: float
    exit_ts: float
    exit_price: float
    market: str
    is_goal: bool
    pnl_maker: float      # P&L with 0% fee
    pnl_taker: float      # P&L with 0.75% fee
    hold_seconds: float
    exit_reason: str


def simulate_exit_strategy(
    goals: list[dict],
    filled_timelines: dict,
    all_ts: list,
    strategy: str,
    position_size: float = 100.0,
    taker_fee: float = 0.0075,
    episodes_per_match: int = 10,
    precision: float = 0.0474,
) -> list[TradeResult]:
    """
    Simulate trades for a match using a specific exit strategy.

    We simulate `episodes_per_match` signals. For each:
    - With probability `precision`, it's a real goal (we enter before the jump)
    - Otherwise, it's a false positive (we enter at a random non-goal time)

    For goals: we enter 30s before the goal timestamp at the pre-jump price.
    For false positives: we enter at random times during the match and exit per strategy.
    """
    results = []

    if not goals or not all_ts or len(all_ts) < 20:
        return results

    # Determine match window (when trading is active)
    match_start = all_ts[0]
    match_end = all_ts[-1]
    match_duration = match_end - match_start

    # Pick a representative market for false positive simulation
    # Use the market with the most price data
    best_tl_name = max(filled_timelines, key=lambda m: len([v for v in filled_timelines[m].values() if v != 0.5]))

    # --- GOAL TRADES (winners) ---
    for g in goals:
        market = g["best_market"]
        tl = filled_timelines[market]
        entry_price = g["best_price_before"]
        goal_ts = g["timestamp"]

        if entry_price < 0.02 or entry_price > 0.98:
            continue

        # Entry: 30 seconds before the goal event
        entry_ts = goal_ts - 30

        # Exit depends on strategy, but for winners we always ride the jump
        # then exit per strategy rules after the jump
        if strategy == "A_30s":
            exit_ts = goal_ts + 30
        elif strategy == "B_2min":
            exit_ts = goal_ts + 120
        elif strategy == "C_5min":
            exit_ts = goal_ts + 300
        elif strategy == "D_next_goal":
            # Hold until next goal or end of match
            next_goals = [gg for gg in goals if gg["timestamp"] > goal_ts + 60]
            exit_ts = next_goals[0]["timestamp"] if next_goals else match_end
        elif strategy == "E_hybrid":
            # Hold until price drops >2pp from peak after goal
            peak = g["best_price_after"]
            exit_ts = match_end
            for ts in all_ts:
                if ts <= goal_ts:
                    continue
                p = get_price_at(tl, ts)
                if p and p < peak - 0.02:
                    exit_ts = ts
                    break

        exit_price = get_price_at(tl, exit_ts) or g["best_price_after"]
        exit_price = min(exit_price, 0.99)

        shares = position_size / entry_price
        gross = shares * exit_price - position_size
        maker_pnl = gross
        taker_pnl = gross - position_size * taker_fee - shares * exit_price * taker_fee

        results.append(TradeResult(
            entry_ts=entry_ts, entry_price=entry_price,
            exit_ts=exit_ts, exit_price=exit_price,
            market=market, is_goal=True,
            pnl_maker=maker_pnl, pnl_taker=taker_pnl,
            hold_seconds=exit_ts - entry_ts,
            exit_reason="goal_captured",
        ))

    # --- FALSE POSITIVE TRADES (losers) ---
    # Number of false positives = episodes - goals caught
    n_false = max(0, episodes_per_match - len(goals))

    # Generate false positive entry times (spread evenly across match)
    if n_false > 0 and match_duration > 600:
        fp_interval = match_duration / (n_false + 1)
        fp_entry_times = [match_start + fp_interval * (k + 1) for k in range(n_false)]

        for entry_ts in fp_entry_times:
            # Use the best timeline for false positive simulation
            tl = filled_timelines[best_tl_name]
            entry_price = get_price_at(tl, entry_ts)
            if not entry_price or entry_price < 0.02 or entry_price > 0.98:
                continue

            # Exit per strategy
            if strategy == "A_30s":
                exit_ts = entry_ts + 30
                exit_reason = "timeout_30s"
            elif strategy == "B_2min":
                exit_ts = entry_ts + 120
                exit_reason = "timeout_2min"
            elif strategy == "C_5min":
                exit_ts = entry_ts + 300
                exit_reason = "timeout_5min"
            elif strategy == "D_next_goal":
                # Hold until next goal by EITHER team
                next_goals = [g for g in goals if g["timestamp"] > entry_ts + 30]
                if next_goals:
                    exit_ts = next_goals[0]["timestamp"]
                    exit_reason = "next_goal"
                else:
                    exit_ts = match_end
                    exit_reason = "match_end"
            elif strategy == "E_hybrid":
                # Hold until price drops >2pp below entry, or 10 minutes pass
                exit_ts = entry_ts + 600  # Max 10 min hold
                exit_reason = "timeout_10min"
                for ts in all_ts:
                    if ts <= entry_ts:
                        continue
                    if ts > entry_ts + 600:
                        break
                    p = get_price_at(tl, ts)
                    if p and p < entry_price - 0.02:
                        exit_ts = ts
                        exit_reason = "stop_loss_2pp"
                        break

            exit_price = get_price_at(tl, exit_ts) or entry_price
            shares = position_size / entry_price
            gross = shares * exit_price - position_size
            maker_pnl = gross
            taker_pnl = gross - position_size * taker_fee - shares * exit_price * taker_fee

            results.append(TradeResult(
                entry_ts=entry_ts, entry_price=entry_price,
                exit_ts=exit_ts, exit_price=exit_price,
                market=best_tl_name, is_goal=False,
                pnl_maker=maker_pnl, pnl_taker=taker_pnl,
                hold_seconds=exit_ts - entry_ts,
                exit_reason=exit_reason,
            ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Exit Strategy Comparison")
    print("=" * 80)

    # Get top matches
    print("\nDiscovering matches...")
    events = get_match_events([100977, 82], limit=100)
    top_events = events[:10]
    print(f"Analyzing top {len(top_events)} matches by volume")

    strategies = [
        ("A_30s",      "A: Sell after 30 seconds"),
        ("B_2min",     "B: Sell after 2 minutes"),
        ("C_5min",     "C: Sell after 5 minutes"),
        ("D_next_goal","D: Hold until next goal event"),
        ("E_hybrid",   "E: Hybrid (hold, stop-loss at -2pp, max 10min)"),
    ]

    # Collect results per strategy across all matches
    strategy_results = {s[0]: [] for s in strategies}
    match_summaries = []

    for i, event in enumerate(top_events):
        title = event["title"][:50]
        markets = event["markets"]
        print(f"\n  [{i+1}/{len(top_events)}] {title}")

        # Pull trades for all 3 markets
        trade_data = {}
        timelines = {}
        for mtype in ["home", "draw", "away"]:
            cid = markets[mtype]["cid"]
            trades = get_trades(cid, max_trades=5000)
            trade_data[mtype] = trades
            timelines[mtype] = build_price_timeline(trades, bucket_seconds=10)
            print(f"    {mtype:>5}: {len(trades)} trades, {len(timelines[mtype])} price points")
            time.sleep(0.5)

        if not all(timelines.values()):
            print("    Skipping — insufficient data")
            continue

        # Detect goals
        goals, filled = detect_goals(timelines)
        print(f"    Goals: {len(goals)}")
        for g in goals:
            print(f"      {g['time_utc']} | best={g['best_market']} +{g['best_jump']:.0%} "
                  f"(${g['best_price_before']:.2f}→${g['best_price_after']:.2f})")

        all_ts = sorted(set().union(*[set(tl.keys()) for tl in filled.values()]))

        # Simulate each strategy
        match_row = {"title": event["title"], "goals": len(goals)}
        for strat_key, strat_name in strategies:
            results = simulate_exit_strategy(
                goals=goals,
                filled_timelines=filled,
                all_ts=all_ts,
                strategy=strat_key,
                position_size=100.0,
            )
            strategy_results[strat_key].extend(results)

            # Match-level summary
            goal_trades = [r for r in results if r.is_goal]
            fp_trades = [r for r in results if not r.is_goal]
            total_maker = sum(r.pnl_maker for r in results)
            total_taker = sum(r.pnl_taker for r in results)

            match_row[f"{strat_key}_maker"] = total_maker
            match_row[f"{strat_key}_taker"] = total_taker
            match_row[f"{strat_key}_trades"] = len(results)
            match_row[f"{strat_key}_fp_cost_maker"] = (
                np.mean([abs(r.pnl_maker) for r in fp_trades]) if fp_trades else 0
            )

        match_summaries.append(match_row)

    # ─── REPORT ───
    print("\n\n" + "=" * 95)
    print("  EXIT STRATEGY COMPARISON — ALL MATCHES COMBINED")
    print("=" * 95)

    print(f"\n  {'Strategy':<45} {'Trades':>7} {'Win$':>8} {'Lose$':>8} "
          f"{'Net/Match':>10} {'Net/Match':>10} {'Annual':>10} {'Annual':>10}")
    print(f"  {'':<45} {'':>7} {'(avg)':>8} {'(avg)':>8} "
          f"{'(maker)':>10} {'(taker)':>10} {'(maker)':>10} {'(taker)':>10}")
    print(f"  {'─' * 93}")

    for strat_key, strat_name in strategies:
        results = strategy_results[strat_key]
        if not results:
            continue

        goal_trades = [r for r in results if r.is_goal]
        fp_trades = [r for r in results if not r.is_goal]

        avg_win_maker = np.mean([r.pnl_maker for r in goal_trades]) if goal_trades else 0
        avg_lose_maker = np.mean([abs(r.pnl_maker) for r in fp_trades]) if fp_trades else 0
        avg_win_taker = np.mean([r.pnl_taker for r in goal_trades]) if goal_trades else 0
        avg_lose_taker = np.mean([abs(r.pnl_taker) for r in fp_trades]) if fp_trades else 0

        total_maker = sum(r.pnl_maker for r in results)
        total_taker = sum(r.pnl_taker for r in results)
        n_matches = len(match_summaries)

        per_match_maker = total_maker / n_matches if n_matches else 0
        per_match_taker = total_taker / n_matches if n_matches else 0
        annual_maker = per_match_maker * 4 * 40
        annual_taker = per_match_taker * 4 * 40

        trades_per_match = len(results) / n_matches if n_matches else 0

        print(f"  {strat_name:<45} {trades_per_match:>6.1f} "
              f"${avg_win_maker:>7.1f} ${avg_lose_maker:>7.2f} "
              f"${per_match_maker:>+9.1f} ${per_match_taker:>+9.1f} "
              f"${annual_maker:>+9.0f} ${annual_taker:>+9.0f}")

    # Detailed breakdown per strategy
    for strat_key, strat_name in strategies:
        results = strategy_results[strat_key]
        if not results:
            continue

        goal_trades = [r for r in results if r.is_goal]
        fp_trades = [r for r in results if not r.is_goal]

        print(f"\n  {'━' * 93}")
        print(f"  {strat_name}")
        print(f"  {'━' * 93}")

        print(f"    Total trades: {len(results)} ({len(goal_trades)} goals, {len(fp_trades)} false positives)")

        if goal_trades:
            avg_hold_goal = np.mean([r.hold_seconds for r in goal_trades])
            print(f"\n    WINNING trades (goals):")
            print(f"      Avg profit (maker): ${np.mean([r.pnl_maker for r in goal_trades]):+.2f}")
            print(f"      Avg profit (taker): ${np.mean([r.pnl_taker for r in goal_trades]):+.2f}")
            print(f"      Avg hold time:      {avg_hold_goal:.0f}s ({avg_hold_goal/60:.1f}min)")
            print(f"      Avg entry price:    ${np.mean([r.entry_price for r in goal_trades]):.3f}")
            print(f"      Avg exit price:     ${np.mean([r.exit_price for r in goal_trades]):.3f}")

        if fp_trades:
            avg_hold_fp = np.mean([r.hold_seconds for r in fp_trades])
            print(f"\n    LOSING trades (false positives):")
            print(f"      Avg loss (maker):   ${np.mean([r.pnl_maker for r in fp_trades]):+.2f}")
            print(f"      Avg loss (taker):   ${np.mean([r.pnl_taker for r in fp_trades]):+.2f}")
            print(f"      Avg hold time:      {avg_hold_fp:.0f}s ({avg_hold_fp/60:.1f}min)")
            print(f"      Avg entry price:    ${np.mean([r.entry_price for r in fp_trades]):.3f}")
            print(f"      Avg exit price:     ${np.mean([r.exit_price for r in fp_trades]):.3f}")

            # Exit reason breakdown
            reasons = pd.Series([r.exit_reason for r in fp_trades]).value_counts()
            print(f"      Exit reasons:")
            for reason, count in reasons.items():
                avg_loss = np.mean([abs(r.pnl_maker) for r in fp_trades if r.exit_reason == reason])
                print(f"        {reason:25s}: {count:>3} trades, avg loss ${avg_loss:.2f}")

            # How many false positives actually made money (price drifted in our favor)?
            fp_winners = sum(1 for r in fp_trades if r.pnl_maker > 0)
            print(f"      FP that made money:  {fp_winners}/{len(fp_trades)} ({fp_winners/len(fp_trades)*100:.0f}%)")

    # ─── PER-MATCH TABLE ───
    print(f"\n\n  {'═' * 93}")
    print(f"  PER-MATCH NET P&L ($100/trade, Maker)")
    print(f"  {'═' * 93}")

    print(f"\n  {'Match':<40}", end="")
    for _, name in strategies:
        short = name.split(":")[0].strip()
        print(f" {short:>10}", end="")
    print()
    print(f"  {'─' * 93}")

    for ms in match_summaries:
        title = ms["title"][:38]
        print(f"  {title:<40}", end="")
        for strat_key, _ in strategies:
            val = ms.get(f"{strat_key}_maker", 0)
            print(f" ${val:>+8.0f}", end="")
        print()

    # Totals
    print(f"  {'─' * 93}")
    print(f"  {'TOTAL':<40}", end="")
    for strat_key, _ in strategies:
        total = sum(ms.get(f"{strat_key}_maker", 0) for ms in match_summaries)
        print(f" ${total:>+8.0f}", end="")
    print()

    print(f"  {'PER MATCH AVG':<40}", end="")
    n = len(match_summaries)
    for strat_key, _ in strategies:
        total = sum(ms.get(f"{strat_key}_maker", 0) for ms in match_summaries)
        print(f" ${total/n:>+8.1f}", end="")
    print()

    # Same for taker
    print(f"\n  PER-MATCH NET P&L ($100/trade, Taker 0.75%)")
    print(f"  {'─' * 93}")
    print(f"  {'TOTAL':<40}", end="")
    for strat_key, _ in strategies:
        total = sum(ms.get(f"{strat_key}_taker", 0) for ms in match_summaries)
        print(f" ${total:>+8.0f}", end="")
    print()
    print(f"  {'PER MATCH AVG':<40}", end="")
    for strat_key, _ in strategies:
        total = sum(ms.get(f"{strat_key}_taker", 0) for ms in match_summaries)
        print(f" ${total/n:>+8.1f}", end="")
    print()

    print(f"\n{'=' * 95}")

    # Save
    rows = []
    for strat_key, strat_name in strategies:
        for r in strategy_results[strat_key]:
            rows.append({
                "strategy": strat_key,
                "entry_ts": r.entry_ts,
                "entry_price": r.entry_price,
                "exit_ts": r.exit_ts,
                "exit_price": r.exit_price,
                "market": r.market,
                "is_goal": r.is_goal,
                "pnl_maker": r.pnl_maker,
                "pnl_taker": r.pnl_taker,
                "hold_seconds": r.hold_seconds,
                "exit_reason": r.exit_reason,
            })
    pd.DataFrame(rows).to_csv("exit_strategy_trades.csv", index=False)
    print(f"\nAll trade data saved to: exit_strategy_trades.csv ({len(rows)} trades)")
