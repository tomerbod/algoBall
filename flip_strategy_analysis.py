"""
AlgoBall — Flip Strategy Simulation
=====================================
"Flip" strategy: hold one position at a time, only exit when the
OPPOSITE team enters the danger zone (22yd), then reverse the bet.

Rules:
1. First box entry by Team A → BUY best market (draw/win based on score)
2. HOLD — no exit on false positives
3. When Team B enters box → SELL current position, BUY opposite market
4. Each "flip" = 1 sell + 1 buy = 2 taker fees
5. Cut off at minute 85 — close all positions to avoid resolution risk
6. Score-aware: buy draw when trailing team attacks, buy win when leading/tied

Compared against:
- Strategy A (30s exit, maker): our current best
- Strategy A (30s exit, taker): baseline taker comparison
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
# Data fetching (reused)
# ---------------------------------------------------------------------------
def get_match_events(tag_ids, limit=100):
    all_events = []
    seen = set()
    for tag_id in tag_ids:
        for offset in range(0, limit, 50):
            resp = requests.get(f"{GAMMA_API}/events", params={
                "tag_id": tag_id, "limit": 50, "offset": offset,
                "order": "volume", "ascending": "false"}, timeout=15)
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
                    info = {"cid": cid, "token": token_yes, "q": m.get("question", "")}
                    if "draw" in q:
                        market_map["draw"] = info
                    elif "home" not in market_map:
                        market_map["home"] = info
                    else:
                        market_map["away"] = info
                if len(market_map) == 3:
                    league = "UCL" if tag_id == 100977 else "EPL"
                    all_events.append({"title": title, "slug": slug, "league": league,
                                       "volume": vol, "markets": market_map})
    all_events.sort(key=lambda x: x["volume"], reverse=True)
    return all_events


def get_trades(condition_id, max_trades=10000):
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


def build_price_timeline(trades, bucket_seconds=10):
    if not trades:
        return {}
    asset_counts = {}
    for t in trades:
        asset_counts[t.get("asset", "")] = asset_counts.get(t.get("asset", ""), 0) + 1
    if not asset_counts:
        return {}
    main_asset = max(asset_counts, key=asset_counts.get)
    main_trades = sorted([t for t in trades if t["asset"] == main_asset], key=lambda t: t["timestamp"])
    if not main_trades:
        return {}
    timeline = {}
    for t in main_trades:
        bucket = (t["timestamp"] // bucket_seconds) * bucket_seconds
        if bucket not in timeline:
            timeline[bucket] = []
        timeline[bucket].append(t["price"])
    return {ts: np.mean(prices) for ts, prices in timeline.items()}


def get_price_at(timeline, ts, bucket_seconds=10):
    bucket = (int(ts) // bucket_seconds) * bucket_seconds
    if bucket in timeline:
        return timeline[bucket]
    for offset in range(bucket_seconds, 300, bucket_seconds):
        if bucket + offset in timeline:
            return timeline[bucket + offset]
        if bucket - offset in timeline:
            return timeline[bucket - offset]
    return None


# ---------------------------------------------------------------------------
# Detect goal events from price jumps
# ---------------------------------------------------------------------------
def detect_goals(timelines, bucket_seconds=10, jump_threshold=0.05):
    all_ts = sorted(set().union(*[set(tl.keys()) for tl in timelines.values()]))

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
    compare_gap = 120 // bucket_seconds

    for i in range(compare_gap, len(all_ts)):
        ts = all_ts[i]
        prev_ts = all_ts[i - compare_gap]
        jumps = {m: filled[m][ts] - filled[m][prev_ts] for m in ["home", "draw", "away"]}
        max_jump = max(abs(j) for j in jumps.values())

        if max_jump >= jump_threshold:
            window_key = ts // 240
            if window_key in seen_windows:
                continue
            seen_windows.add(window_key)

            best_market = max(jumps, key=jumps.get)
            if jumps[best_market] <= 0:
                continue

            # Infer which team is attacking based on price movements
            # If home_win goes up OR draw goes up (when away was leading) → home attacking
            # If away_win goes up OR draw goes up (when home was leading) → away attacking
            home_p = filled["home"][prev_ts]
            away_p = filled["away"][prev_ts]

            if jumps["home"] > jumps["away"] and jumps["home"] > 0:
                attacking_team = "home"
            elif jumps["away"] > jumps["home"] and jumps["away"] > 0:
                attacking_team = "away"
            elif jumps["draw"] > 0:
                # Draw went up → trailing team scored
                attacking_team = "away" if home_p > away_p else "home"
            else:
                attacking_team = "unknown"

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
                "attacking_team": attacking_team,
            })

    return goals, filled, all_ts


# ---------------------------------------------------------------------------
# Simulate the flip strategy
# ---------------------------------------------------------------------------
@dataclass
class FlipTrade:
    entry_ts: float
    entry_price: float
    exit_ts: float
    exit_price: float
    market: str
    exit_reason: str       # "flip", "cutoff_85min", "match_end"
    hold_seconds: float
    pnl_gross: float
    captured_goal: bool    # Did a goal happen while holding this position?


def simulate_flip_strategy(
    goals: list,
    filled_timelines: dict,
    all_ts: list,
    position_size: float = 100.0,
    cutoff_minutes: int = 85,
) -> list[FlipTrade]:
    """
    Simulate the flip strategy on a single match.

    We simulate box entries as follows:
    - Each detected goal event represents a box entry that resulted in a goal
    - Between goals, we simulate false positive box entries at regular intervals
      (roughly every 3-5 minutes, representing the ~10 episodes per team per match)
    - On each box entry, we check which team is attacking
    - If same team as current position → hold (no action)
    - If opposite team → FLIP (sell current, buy new)
    - At minute 85 → close everything
    """
    if not goals or not all_ts:
        return []

    trades = []
    match_start = all_ts[0]
    match_end = all_ts[-1]
    match_duration = match_end - match_start

    # Approximate 85 minutes in the match
    # A football match is ~105 min including halftime
    # If trading starts ~15min before kickoff, minute 85 of play ≈ 100min from trading start
    cutoff_ts = match_start + cutoff_minutes * 60
    if cutoff_ts > match_end:
        cutoff_ts = match_end - 60  # At least 1 min before end

    # Generate all "box entry" events:
    # Real goals + synthetic false positives spread across the match
    box_entries = []

    # Add real goals
    for g in goals:
        if g["timestamp"] < cutoff_ts:
            box_entries.append({
                "ts": g["timestamp"],
                "attacking_team": g["attacking_team"],
                "is_goal": True,
                "best_market": g["best_market"],
                "best_jump": g["best_jump"],
                "best_price_before": g["best_price_before"],
            })

    # Add synthetic false positives (alternating teams, every ~4 minutes)
    fp_interval = 240  # 4 minutes between box entries
    current_ts = match_start + 60  # Start 1 min into trading
    team_toggle = True  # Alternate home/away attacks

    while current_ts < cutoff_ts:
        # Don't add a FP too close to a real goal (within 60s)
        near_goal = any(abs(g["timestamp"] - current_ts) < 60 for g in goals)
        if not near_goal:
            attacking = "home" if team_toggle else "away"

            # Determine best market for this team's attack based on current prices
            home_p = get_price_at(filled_timelines["home"], current_ts)
            away_p = get_price_at(filled_timelines["away"], current_ts)
            draw_p = get_price_at(filled_timelines["draw"], current_ts)

            if home_p and away_p and draw_p:
                if attacking == "home":
                    # If home is trailing (away_p > home_p), buy draw
                    best_market = "draw" if away_p > home_p + 0.1 else "home"
                else:
                    best_market = "draw" if home_p > away_p + 0.1 else "away"

                entry_p = get_price_at(filled_timelines[best_market], current_ts)
                if entry_p and 0.02 < entry_p < 0.98:
                    box_entries.append({
                        "ts": current_ts,
                        "attacking_team": attacking,
                        "is_goal": False,
                        "best_market": best_market,
                        "best_jump": 0,
                        "best_price_before": entry_p,
                    })

            team_toggle = not team_toggle
        current_ts += fp_interval

    # Sort all entries by timestamp
    box_entries.sort(key=lambda e: e["ts"])

    if not box_entries:
        return []

    # --- Simulate the flip strategy ---
    current_position = None  # {"market": str, "entry_ts": float, "entry_price": float, "team": str}

    for entry in box_entries:
        ts = entry["ts"]
        attacking = entry["attacking_team"]
        new_market = entry["best_market"]

        if current_position is None:
            # First entry — open position
            entry_price = get_price_at(filled_timelines[new_market], ts)
            if entry_price and 0.02 < entry_price < 0.98:
                current_position = {
                    "market": new_market,
                    "entry_ts": ts,
                    "entry_price": entry_price,
                    "team": attacking,
                    "captured_goal": entry["is_goal"],
                }
        else:
            # Position exists — check if we need to flip
            same_team = (attacking == current_position["team"])
            same_market = (new_market == current_position["market"])

            if same_team or same_market:
                # Same team attacking or same market — just hold
                if entry["is_goal"]:
                    current_position["captured_goal"] = True
                continue

            # FLIP: close current position, open new one
            exit_price = get_price_at(filled_timelines[current_position["market"]], ts)
            if exit_price is None:
                continue

            shares = position_size / current_position["entry_price"]
            pnl = shares * exit_price - position_size

            trades.append(FlipTrade(
                entry_ts=current_position["entry_ts"],
                entry_price=current_position["entry_price"],
                exit_ts=ts,
                exit_price=exit_price,
                market=current_position["market"],
                exit_reason="flip",
                hold_seconds=ts - current_position["entry_ts"],
                pnl_gross=pnl,
                captured_goal=current_position["captured_goal"],
            ))

            # Open new position
            entry_price = get_price_at(filled_timelines[new_market], ts)
            if entry_price and 0.02 < entry_price < 0.98:
                current_position = {
                    "market": new_market,
                    "entry_ts": ts,
                    "entry_price": entry_price,
                    "team": attacking,
                    "captured_goal": entry["is_goal"],
                }
            else:
                current_position = None

    # Close final position at cutoff
    if current_position:
        exit_ts = cutoff_ts
        exit_price = get_price_at(filled_timelines[current_position["market"]], exit_ts)
        if exit_price:
            shares = position_size / current_position["entry_price"]
            pnl = shares * exit_price - position_size

            trades.append(FlipTrade(
                entry_ts=current_position["entry_ts"],
                entry_price=current_position["entry_price"],
                exit_ts=exit_ts,
                exit_price=exit_price,
                market=current_position["market"],
                exit_reason="cutoff_85min",
                hold_seconds=exit_ts - current_position["entry_ts"],
                pnl_gross=pnl,
                captured_goal=current_position["captured_goal"],
            ))

    return trades


# ---------------------------------------------------------------------------
# Strategy A (30s exit) for comparison
# ---------------------------------------------------------------------------
def simulate_strategy_a(goals, filled_timelines, all_ts, position_size=100.0,
                         episodes_per_match=10, precision=0.0474):
    results = []
    if not goals or not all_ts:
        return results

    match_start = all_ts[0]
    match_end = all_ts[-1]

    for g in goals:
        market = g["best_market"]
        tl = filled_timelines[market]
        entry_price = g["best_price_before"]
        if not entry_price or entry_price < 0.02 or entry_price > 0.98:
            continue

        entry_ts = g["timestamp"] - 30
        exit_ts = g["timestamp"] + 30
        exit_price = get_price_at(tl, exit_ts) or g["best_price_after"]
        exit_price = min(exit_price, 0.99)

        shares = position_size / entry_price
        pnl = shares * exit_price - position_size

        results.append({"pnl": pnl, "is_goal": True, "hold_seconds": 60})

    # False positives
    n_false = max(0, episodes_per_match - len(goals))
    for _ in range(n_false):
        results.append({"pnl": 0, "is_goal": False, "hold_seconds": 30})

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Flip Strategy vs. Strategy A Comparison")
    print("=" * 90)

    events = get_match_events([100977, 82], limit=100)
    top_events = events[:10]
    print(f"Analyzing top {len(top_events)} matches\n")

    TAKER_FEE = 0.0075
    POSITION = 100.0

    all_flip_trades = []
    all_a_results = []
    match_rows = []

    for i, event in enumerate(top_events):
        title = event["title"][:50]
        markets = event["markets"]
        print(f"  [{i+1}/{len(top_events)}] {title}")

        # Pull trades
        timelines = {}
        for mtype in ["home", "draw", "away"]:
            trades = get_trades(markets[mtype]["cid"], max_trades=5000)
            timelines[mtype] = build_price_timeline(trades, bucket_seconds=10)
            time.sleep(0.4)

        if not all(timelines.values()):
            print("    Skipping")
            continue

        goals, filled, all_ts = detect_goals(timelines)
        print(f"    Goals detected: {len(goals)}")

        # --- Flip strategy ---
        flip_trades = simulate_flip_strategy(goals, filled, all_ts, position_size=POSITION)
        all_flip_trades.extend(flip_trades)

        # Calculate flip P&L
        flip_gross = sum(t.pnl_gross for t in flip_trades)
        n_flips = sum(1 for t in flip_trades if t.exit_reason == "flip")
        n_cutoff = sum(1 for t in flip_trades if t.exit_reason == "cutoff_85min")
        total_positions = len(flip_trades)

        # Taker fees: each position = 1 buy + 1 sell = 2 fees
        flip_taker_fees = total_positions * 2 * POSITION * TAKER_FEE
        # But wait — on a flip, the sell of old and buy of new happen simultaneously
        # So it's: initial buy fee + per-flip (sell fee + buy fee) + final sell fee
        # = (1 + n_flips * 2 + 1) * fee... actually each position has its own buy and sell
        # Simpler: count total transactions
        total_transactions = total_positions * 2  # Each position = buy + sell
        flip_taker_fees = total_transactions * POSITION * TAKER_FEE

        flip_net_maker = flip_gross
        flip_net_taker = flip_gross - flip_taker_fees

        goals_captured = sum(1 for t in flip_trades if t.captured_goal)

        # --- Strategy A ---
        a_results = simulate_strategy_a(goals, filled, all_ts, position_size=POSITION)
        all_a_results.extend(a_results)

        a_gross = sum(r["pnl"] for r in a_results)
        a_total_trades = len(a_results)
        a_taker_fees = a_total_trades * 2 * POSITION * TAKER_FEE
        a_net_maker = a_gross
        a_net_taker = a_gross - a_taker_fees

        # Print match summary
        print(f"    FLIP: {total_positions} positions ({n_flips} flips + {n_cutoff} cutoff) | "
              f"Goals captured: {goals_captured} | "
              f"Maker: ${flip_net_maker:+.0f} | Taker: ${flip_net_taker:+.0f}")
        print(f"    A(30s): {a_total_trades} trades | "
              f"Maker: ${a_net_maker:+.0f} | Taker: ${a_net_taker:+.0f}")

        for t in flip_trades:
            hold_min = t.hold_seconds / 60
            ts = datetime.fromtimestamp(t.entry_ts, timezone.utc).strftime("%H:%M")
            goal_str = "GOAL" if t.captured_goal else "    "
            print(f"      {ts} | {t.market:>5} @ ${t.entry_price:.2f} → ${t.exit_price:.2f} "
                  f"| {hold_min:>5.1f}min | ${t.pnl_gross:>+7.1f} | {t.exit_reason} {goal_str}")

        match_rows.append({
            "title": event["title"],
            "flip_positions": total_positions,
            "flip_flips": n_flips,
            "flip_goals": goals_captured,
            "flip_maker": flip_net_maker,
            "flip_taker": flip_net_taker,
            "flip_fees": flip_taker_fees,
            "a_trades": a_total_trades,
            "a_maker": a_net_maker,
            "a_taker": a_net_taker,
            "a_fees": a_taker_fees,
        })
        print()

    # ─── AGGREGATE REPORT ───
    n_matches = len(match_rows)
    print("\n" + "=" * 90)
    print("  AGGREGATE COMPARISON")
    print("=" * 90)

    # Flip totals
    flip_total_positions = sum(r["flip_positions"] for r in match_rows)
    flip_total_flips = sum(r["flip_flips"] for r in match_rows)
    flip_total_goals = sum(r["flip_goals"] for r in match_rows)
    flip_total_maker = sum(r["flip_maker"] for r in match_rows)
    flip_total_taker = sum(r["flip_taker"] for r in match_rows)
    flip_total_fees = sum(r["flip_fees"] for r in match_rows)

    # A totals
    a_total_trades = sum(r["a_trades"] for r in match_rows)
    a_total_maker = sum(r["a_maker"] for r in match_rows)
    a_total_taker = sum(r["a_taker"] for r in match_rows)
    a_total_fees = sum(r["a_fees"] for r in match_rows)

    print(f"""
  FLIP STRATEGY (hold + flip on opposite box entry, 85min cutoff):
    Total positions:      {flip_total_positions} across {n_matches} matches ({flip_total_positions/n_matches:.1f}/match)
    Total flips:          {flip_total_flips} ({flip_total_flips/n_matches:.1f}/match)
    Goals captured:       {flip_total_goals}
    Total taker fees:     ${flip_total_fees:.0f} (${flip_total_fees/n_matches:.0f}/match)

    Net P&L (Maker):      ${flip_total_maker:+.0f} total, ${flip_total_maker/n_matches:+.1f}/match
    Net P&L (Taker):      ${flip_total_taker:+.0f} total, ${flip_total_taker/n_matches:+.1f}/match

    Annual (Maker, 4/wk, 40wks): ${flip_total_maker/n_matches * 4 * 40:+,.0f}
    Annual (Taker, 4/wk, 40wks): ${flip_total_taker/n_matches * 4 * 40:+,.0f}

  STRATEGY A (30s exit, buy/sell each signal):
    Total trades:         {a_total_trades} across {n_matches} matches ({a_total_trades/n_matches:.1f}/match)
    Total taker fees:     ${a_total_fees:.0f} (${a_total_fees/n_matches:.0f}/match)

    Net P&L (Maker):      ${a_total_maker:+.0f} total, ${a_total_maker/n_matches:+.1f}/match
    Net P&L (Taker):      ${a_total_taker:+.0f} total, ${a_total_taker/n_matches:+.1f}/match

    Annual (Maker, 4/wk, 40wks): ${a_total_maker/n_matches * 4 * 40:+,.0f}
    Annual (Taker, 4/wk, 40wks): ${a_total_taker/n_matches * 4 * 40:+,.0f}
""")

    # Per-match comparison table
    print(f"  {'─' * 88}")
    print(f"  {'Match':<40} {'FLIP Maker':>10} {'FLIP Taker':>11} {'A Maker':>9} {'A Taker':>9} {'Fees Saved':>10}")
    print(f"  {'─' * 88}")

    for r in match_rows:
        title = r["title"][:38]
        fees_saved = r["a_fees"] - r["flip_fees"]
        print(f"  {title:<40} ${r['flip_maker']:>+8.0f} ${r['flip_taker']:>+9.0f} "
              f"${r['a_maker']:>+7.0f} ${r['a_taker']:>+7.0f} ${fees_saved:>+8.0f}")

    print(f"  {'─' * 88}")
    fees_saved_total = a_total_fees - flip_total_fees
    print(f"  {'TOTAL':<40} ${flip_total_maker:>+8.0f} ${flip_total_taker:>+9.0f} "
          f"${a_total_maker:>+7.0f} ${a_total_taker:>+7.0f} ${fees_saved_total:>+8.0f}")
    print(f"  {'PER MATCH':<40} ${flip_total_maker/n_matches:>+8.1f} ${flip_total_taker/n_matches:>+9.1f} "
          f"${a_total_maker/n_matches:>+7.1f} ${a_total_taker/n_matches:>+7.1f} ${fees_saved_total/n_matches:>+8.1f}")

    # Flip trade details
    print(f"\n  {'─' * 88}")
    print(f"  FLIP STRATEGY — TRADE DETAIL STATS")
    print(f"  {'─' * 88}")

    goal_trades = [t for t in all_flip_trades if t.captured_goal]
    no_goal_trades = [t for t in all_flip_trades if not t.captured_goal]

    if goal_trades:
        print(f"\n    Trades that captured a goal ({len(goal_trades)}):")
        print(f"      Avg gross P&L:  ${np.mean([t.pnl_gross for t in goal_trades]):+.2f}")
        print(f"      Avg hold time:  {np.mean([t.hold_seconds for t in goal_trades])/60:.1f} min")
        print(f"      Avg entry:      ${np.mean([t.entry_price for t in goal_trades]):.3f}")

    if no_goal_trades:
        print(f"\n    Trades WITHOUT a goal ({len(no_goal_trades)}):")
        print(f"      Avg gross P&L:  ${np.mean([t.pnl_gross for t in no_goal_trades]):+.2f}")
        print(f"      Median P&L:     ${np.median([t.pnl_gross for t in no_goal_trades]):+.2f}")
        print(f"      Avg hold time:  {np.mean([t.hold_seconds for t in no_goal_trades])/60:.1f} min")
        winners = sum(1 for t in no_goal_trades if t.pnl_gross > 0)
        print(f"      Made money:     {winners}/{len(no_goal_trades)} ({winners/len(no_goal_trades)*100:.0f}%)")

        by_reason = {}
        for t in no_goal_trades:
            if t.exit_reason not in by_reason:
                by_reason[t.exit_reason] = []
            by_reason[t.exit_reason].append(t)
        print(f"\n      By exit reason:")
        for reason, ts in by_reason.items():
            avg_pnl = np.mean([t.pnl_gross for t in ts])
            print(f"        {reason:20s}: {len(ts)} trades, avg P&L ${avg_pnl:+.2f}")

    print(f"\n{'=' * 90}")

    # Save
    rows = []
    for t in all_flip_trades:
        rows.append({
            "strategy": "flip",
            "entry_ts": t.entry_ts, "entry_price": t.entry_price,
            "exit_ts": t.exit_ts, "exit_price": t.exit_price,
            "market": t.market, "exit_reason": t.exit_reason,
            "hold_seconds": t.hold_seconds, "pnl_gross": t.pnl_gross,
            "captured_goal": t.captured_goal,
        })
    pd.DataFrame(rows).to_csv("flip_strategy_trades.csv", index=False)
    print(f"\nSaved to: flip_strategy_trades.csv ({len(rows)} trades)")
