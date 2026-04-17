"""
AlgoBall — Polymarket Match Price Analysis
===========================================
Pull per-trade data for football matches on Polymarket.
Measure:
1. Price jump on goals (by match state)
2. Price movement during non-goal periods (false positive cost)
3. Timing: how fast the market reacts after a goal
4. Bid-ask spread / liquidity during live matches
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
CLOB_API = "https://clob.polymarket.com"


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------
def get_match_events(tag_id: int, limit: int = 200) -> list[dict]:
    """Get match events for a league (tag_id: 100977=UCL, 82=EPL)."""
    events = []
    for offset in range(0, limit, 50):
        resp = requests.get(f"{GAMMA_API}/events", params={
            "tag_id": tag_id,
            "limit": 50,
            "offset": offset,
            "order": "volume",
            "ascending": "false",
        }, timeout=15)
        batch = resp.json()
        if not batch:
            break
        events.extend(batch)
    return events


def get_trades_for_market(condition_id: str, max_trades: int = 10000) -> list[dict]:
    """Pull all trades for a specific market using Data API."""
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
        time.sleep(0.5)  # Rate limit
    return all_trades


# ---------------------------------------------------------------------------
# Trade analysis
# ---------------------------------------------------------------------------
@dataclass
class PriceJump:
    """A detected price jump in the trade data."""
    timestamp: float
    time_utc: str
    price_before: float
    price_after: float
    jump_pct: float          # Percentage points (e.g. 0.15 = 15pp)
    direction: str           # "UP" or "DOWN"
    trades_in_window: int    # Number of trades in the 2-min window
    volume_in_window: float  # Dollar volume


@dataclass
class MatchTradeAnalysis:
    """Full trade analysis for one match market."""
    title: str
    condition_id: str
    league: str
    total_trades: int
    trade_time_range: str

    # Price jumps (potential goals)
    jumps: list[PriceJump]

    # Price stability (non-jump periods)
    avg_2min_volatility: float    # Average price change in 2-min buckets (non-jump)
    median_2min_volatility: float
    max_2min_volatility: float

    # Liquidity
    avg_trades_per_2min: float
    avg_volume_per_2min: float


def analyze_match_trades(
    trades: list[dict],
    title: str,
    condition_id: str,
    league: str,
    jump_threshold: float = 0.05,  # 5 percentage point jump = potential goal
) -> Optional[MatchTradeAnalysis]:
    """Analyze trades for a single match market."""
    if not trades:
        return None

    # Sort by timestamp
    trades.sort(key=lambda t: t["timestamp"])

    # Get the dominant asset (Yes token) — use the most traded one
    asset_counts = {}
    for t in trades:
        a = t.get("asset", "")
        asset_counts[a] = asset_counts.get(a, 0) + 1
    main_asset = max(asset_counts, key=asset_counts.get)

    # Filter to main asset trades only
    main_trades = [t for t in trades if t["asset"] == main_asset]
    if len(main_trades) < 10:
        return None

    first_ts = main_trades[0]["timestamp"]
    last_ts = main_trades[-1]["timestamp"]

    # Build 2-minute price buckets
    bucket_size = 120  # 2 minutes
    buckets = []
    current_ts = first_ts

    while current_ts < last_ts:
        bucket_trades = [
            t for t in main_trades
            if current_ts <= t["timestamp"] < current_ts + bucket_size
        ]
        if bucket_trades:
            prices = [t["price"] for t in bucket_trades]
            volume = sum(t["size"] for t in bucket_trades)
            buckets.append({
                "ts": current_ts,
                "avg_price": np.mean(prices),
                "min_price": min(prices),
                "max_price": max(prices),
                "num_trades": len(bucket_trades),
                "volume": volume,
            })
        current_ts += bucket_size

    if len(buckets) < 3:
        return None

    # Detect price jumps between consecutive buckets
    jumps = []
    price_changes = []

    for i in range(1, len(buckets)):
        diff = buckets[i]["avg_price"] - buckets[i - 1]["avg_price"]
        price_changes.append(abs(diff))

        if abs(diff) >= jump_threshold:
            direction = "UP" if diff > 0 else "DOWN"
            t = datetime.fromtimestamp(buckets[i]["ts"], timezone.utc)
            jumps.append(PriceJump(
                timestamp=buckets[i]["ts"],
                time_utc=t.strftime("%Y-%m-%d %H:%M"),
                price_before=buckets[i - 1]["avg_price"],
                price_after=buckets[i]["avg_price"],
                jump_pct=diff,
                direction=direction,
                trades_in_window=buckets[i]["num_trades"],
                volume_in_window=buckets[i]["volume"],
            ))

    # Calculate volatility for non-jump periods
    non_jump_changes = [c for c in price_changes if c < jump_threshold]

    # Liquidity stats
    all_trade_counts = [b["num_trades"] for b in buckets]
    all_volumes = [b["volume"] for b in buckets]

    time_range_str = (
        f"{datetime.fromtimestamp(first_ts, timezone.utc).strftime('%Y-%m-%d %H:%M')} — "
        f"{datetime.fromtimestamp(last_ts, timezone.utc).strftime('%H:%M')}"
    )

    return MatchTradeAnalysis(
        title=title,
        condition_id=condition_id,
        league=league,
        total_trades=len(main_trades),
        trade_time_range=time_range_str,
        jumps=jumps,
        avg_2min_volatility=np.mean(non_jump_changes) if non_jump_changes else 0,
        median_2min_volatility=np.median(non_jump_changes) if non_jump_changes else 0,
        max_2min_volatility=max(non_jump_changes) if non_jump_changes else 0,
        avg_trades_per_2min=np.mean(all_trade_counts),
        avg_volume_per_2min=np.mean(all_volumes),
    )


# ---------------------------------------------------------------------------
# Per-second goal reaction timing
# ---------------------------------------------------------------------------
def measure_goal_reaction(trades: list[dict], jump: PriceJump) -> dict:
    """
    For a detected price jump (goal), measure exactly how fast the market reacted.
    Look at individual trades in the 60 seconds before and after the jump.
    """
    # Get the dominant asset
    asset_counts = {}
    for t in trades:
        a = t.get("asset", "")
        asset_counts[a] = asset_counts.get(a, 0) + 1
    main_asset = max(asset_counts, key=asset_counts.get)

    # Trades within ±120 seconds of the jump
    window_trades = [
        t for t in trades
        if t["asset"] == main_asset
        and abs(t["timestamp"] - jump.timestamp) < 120
    ]
    window_trades.sort(key=lambda t: t["timestamp"])

    if not window_trades:
        return {}

    # Find the first trade that crosses the midpoint of the jump
    midpoint = (jump.price_before + jump.price_after) / 2
    first_cross_ts = None

    for t in window_trades:
        if jump.direction == "UP" and t["price"] >= midpoint:
            first_cross_ts = t["timestamp"]
            break
        elif jump.direction == "DOWN" and t["price"] <= midpoint:
            first_cross_ts = t["timestamp"]
            break

    # Find the first trade at the new price level (within 2% of jump target)
    target = jump.price_after
    tolerance = 0.02
    first_target_ts = None
    for t in window_trades:
        if abs(t["price"] - target) < tolerance:
            first_target_ts = t["timestamp"]
            break

    # Measure seconds from pre-jump price to midpoint and target
    pre_jump_trades = [t for t in window_trades if t["timestamp"] < jump.timestamp - 60]
    baseline_ts = pre_jump_trades[-1]["timestamp"] if pre_jump_trades else jump.timestamp - 120

    return {
        "jump_time": jump.time_utc,
        "jump_size": f"{jump.jump_pct:+.1%}",
        "seconds_to_midpoint": (first_cross_ts - baseline_ts) if first_cross_ts else None,
        "seconds_to_target": (first_target_ts - baseline_ts) if first_target_ts else None,
        "trades_in_window": len(window_trades),
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(analyses: list[MatchTradeAnalysis]) -> str:
    lines = []
    lines.append("=" * 90)
    lines.append("  ALGOBALL — POLYMARKET LIVE MATCH PRICE ANALYSIS")
    lines.append("=" * 90)

    lines.append(f"\n  Matches analyzed: {len(analyses)}")
    total_trades = sum(a.total_trades for a in analyses)
    total_jumps = sum(len(a.jumps) for a in analyses)
    lines.append(f"  Total trades: {total_trades:,}")
    lines.append(f"  Total price jumps (>5pp): {total_jumps}")

    # Aggregate jump statistics
    all_jumps = []
    for a in analyses:
        all_jumps.extend(a.jumps)

    up_jumps = [j for j in all_jumps if j.direction == "UP"]
    down_jumps = [j for j in all_jumps if j.direction == "DOWN"]

    lines.append(f"\n  {'─' * 80}")
    lines.append(f"  PRICE JUMPS (likely goals / major events)")
    lines.append(f"  {'─' * 80}")
    lines.append(f"  Total jumps >5pp:        {len(all_jumps)}")
    lines.append(f"  Upward (home/fav scores): {len(up_jumps)}")
    lines.append(f"  Downward (away scores):   {len(down_jumps)}")

    if all_jumps:
        abs_jumps = [abs(j.jump_pct) for j in all_jumps]
        lines.append(f"\n  Jump size (absolute):")
        lines.append(f"    Mean:   {np.mean(abs_jumps)*100:.1f} percentage points")
        lines.append(f"    Median: {np.median(abs_jumps)*100:.1f} pp")
        lines.append(f"    Min:    {np.min(abs_jumps)*100:.1f} pp")
        lines.append(f"    Max:    {np.max(abs_jumps)*100:.1f} pp")

        # Distribution
        for threshold in [5, 8, 10, 15, 20, 30]:
            count = sum(1 for j in abs_jumps if j * 100 >= threshold)
            lines.append(f"    >= {threshold:>2}pp: {count} / {len(abs_jumps)} ({count/len(abs_jumps)*100:.0f}%)")

        # Volume during jumps
        jump_vols = [j.volume_in_window for j in all_jumps]
        lines.append(f"\n  Volume during jump (2-min window):")
        lines.append(f"    Mean:   ${np.mean(jump_vols):,.0f}")
        lines.append(f"    Median: ${np.median(jump_vols):,.0f}")

    # Non-jump volatility (false positive cost proxy)
    lines.append(f"\n  {'─' * 80}")
    lines.append(f"  NON-JUMP VOLATILITY (false positive cost)")
    lines.append(f"  {'─' * 80}")

    all_avg_vol = [a.avg_2min_volatility for a in analyses]
    all_med_vol = [a.median_2min_volatility for a in analyses]
    all_max_vol = [a.max_2min_volatility for a in analyses]

    lines.append(f"  Average 2-min price change (non-jump):")
    lines.append(f"    Mean across matches:   {np.mean(all_avg_vol)*100:.2f} pp")
    lines.append(f"    Median across matches: {np.mean(all_med_vol)*100:.2f} pp")
    lines.append(f"    Max non-jump move:     {np.mean(all_max_vol)*100:.2f} pp")
    lines.append(f"\n  => If you buy and sell within 2 min with no goal,")
    lines.append(f"     expected price slippage: ~{np.mean(all_avg_vol)*100:.2f} pp")

    # Liquidity
    lines.append(f"\n  {'─' * 80}")
    lines.append(f"  LIQUIDITY DURING LIVE MATCHES")
    lines.append(f"  {'─' * 80}")

    avg_trades = [a.avg_trades_per_2min for a in analyses]
    avg_vols = [a.avg_volume_per_2min for a in analyses]
    lines.append(f"  Avg trades per 2-min:  {np.mean(avg_trades):.1f}")
    lines.append(f"  Avg volume per 2-min:  ${np.mean(avg_vols):,.0f}")

    # Per-match detail
    lines.append(f"\n  {'─' * 80}")
    lines.append(f"  PER-MATCH DETAILS")
    lines.append(f"  {'─' * 80}")

    for a in analyses:
        lines.append(f"\n  {a.title[:65]} [{a.league}]")
        lines.append(f"    Trades: {a.total_trades:,} | Time: {a.trade_time_range}")
        lines.append(f"    Jumps: {len(a.jumps)} | Avg non-jump vol: {a.avg_2min_volatility*100:.2f}pp")
        for j in a.jumps:
            lines.append(f"      {j.time_utc} | {j.price_before:.2f} -> {j.price_after:.2f} "
                         f"({j.direction} {abs(j.jump_pct)*100:.1f}pp) | "
                         f"trades={j.trades_in_window} vol=${j.volume_in_window:,.0f}")

    # STRATEGY P&L MODEL
    lines.append(f"\n  {'=' * 80}")
    lines.append(f"  STRATEGY P&L MODEL")
    lines.append(f"  {'=' * 80}")

    if all_jumps:
        avg_jump = np.mean(abs_jumps)
        avg_nonjump_cost = np.mean(all_avg_vol)

        # Scenarios with different signal precision rates
        for precision in [0.01, 0.02, 0.03, 0.05, 0.10]:
            # Per 100 trades
            wins = precision * 100
            losses = 100 - wins
            # Winner profit: jump size (using maker orders = 0% fee)
            win_profit = wins * avg_jump
            # Loser cost: slippage only (maker fee = 0%)
            loss_cost = losses * avg_nonjump_cost
            net = win_profit - loss_cost
            roi = net  # as fraction of position

            lines.append(f"\n    Precision={precision*100:.0f}% | "
                         f"Win ${wins:.1f} × {avg_jump*100:.1f}pp = +{win_profit*100:.1f}pp | "
                         f"Lose {losses:.0f} × {avg_nonjump_cost*100:.2f}pp = -{loss_cost*100:.1f}pp | "
                         f"Net: {'+' if net > 0 else ''}{net*100:.1f}pp {'PROFITABLE' if net > 0 else 'LOSS'}")

    lines.append(f"\n{'=' * 90}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Polymarket Live Match Price Analysis")
    print("=" * 60)

    # Get top matches by volume
    print("\nDiscovering matches...")
    ucl_events = get_match_events(100977, limit=100)
    epl_events = get_match_events(82, limit=100)

    # Filter to actual match events (not tournament winners)
    def is_match_event(e):
        title = e.get("title", "")
        return ("vs." in title or " FC" in title) and "Winner" not in title

    matches = []
    for e in ucl_events:
        if is_match_event(e):
            markets = e.get("markets", [])
            vol = sum(float(m.get("volume", 0) or 0) for m in markets)
            # Take the home-win market (first market, usually moneyline)
            if markets:
                m = markets[0]
                tokens = json.loads(m.get("clobTokenIds", "[]"))
                matches.append({
                    "title": e.get("title", "?"),
                    "league": "UCL",
                    "volume": vol,
                    "condition_id": m.get("conditionId", ""),
                    "token_id": tokens[0] if tokens else "",
                    "question": m.get("question", ""),
                })
    for e in epl_events:
        if is_match_event(e):
            markets = e.get("markets", [])
            vol = sum(float(m.get("volume", 0) or 0) for m in markets)
            if markets:
                m = markets[0]
                tokens = json.loads(m.get("clobTokenIds", "[]"))
                matches.append({
                    "title": e.get("title", "?"),
                    "league": "EPL",
                    "volume": vol,
                    "condition_id": m.get("conditionId", ""),
                    "token_id": tokens[0] if tokens else "",
                    "question": m.get("question", ""),
                })

    # Sort by volume, take top 15
    matches.sort(key=lambda x: x["volume"], reverse=True)
    top_matches = matches[:15]

    print(f"Found {len(matches)} matches, analyzing top {len(top_matches)} by volume")

    # Pull trade data and analyze each match
    analyses = []
    all_trade_data = {}  # Store for reaction timing analysis

    for i, match in enumerate(top_matches):
        title = match["title"][:55]
        cid = match["condition_id"]
        print(f"\n  [{i+1}/{len(top_matches)}] {title}...", end=" ", flush=True)

        trades = get_trades_for_market(cid, max_trades=10000)
        if not trades:
            print("no trades")
            continue

        print(f"{len(trades)} trades", end=" ", flush=True)
        all_trade_data[cid] = trades

        analysis = analyze_match_trades(trades, match["title"], cid, match["league"])
        if analysis:
            analyses.append(analysis)
            print(f"| {len(analysis.jumps)} jumps")
        else:
            print("| insufficient data")

        time.sleep(1)  # Rate limit

    # Generate report
    report = generate_report(analyses)
    print(report)

    # Save report
    with open("polymarket_report.txt", "w") as f:
        f.write(report)
    print(f"\nReport saved to: polymarket_report.txt")

    # Measure goal reaction timing for all detected jumps
    print("\n\n=== GOAL REACTION TIMING ===")
    for a in analyses:
        if a.jumps:
            trades = all_trade_data.get(a.condition_id, [])
            for j in a.jumps:
                reaction = measure_goal_reaction(trades, j)
                if reaction:
                    print(f"  {a.title[:40]} | {reaction['jump_time']} | "
                          f"{reaction['jump_size']} | "
                          f"midpoint: {reaction['seconds_to_midpoint']}s | "
                          f"target: {reaction['seconds_to_target']}s")

    # Save all trade data for further analysis
    all_rows = []
    for cid, trades in all_trade_data.items():
        for t in trades:
            all_rows.append({
                "condition_id": cid,
                "timestamp": t.get("timestamp"),
                "side": t.get("side"),
                "price": t.get("price"),
                "size": t.get("size"),
                "asset": t.get("asset"),
                "outcome": t.get("outcome"),
                "title": t.get("title", ""),
            })
    df = pd.DataFrame(all_rows)
    df.to_csv("polymarket_trades.csv", index=False)
    print(f"\nAll trades saved to: polymarket_trades.csv ({len(all_rows):,} trades)")
