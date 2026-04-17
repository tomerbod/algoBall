"""
AlgoBall — Multi-Zone Ball Position Analysis
=============================================
Test different distance thresholds from goal to find the sweet spot where:
- Lead time before goal is > 3 seconds (enough to place a Polymarket order)
- Signal precision is high enough to overcome trading costs (~1.75%)

Zones tested (StatsBomb 120-yard pitch):
  Zone 18 (penalty box): x >= 102  (18 yards from goal)
  Zone 22:               x >= 98   (22 yards)
  Zone 25:               x >= 95   (25 yards)
  Zone 28:               x >= 92   (28 yards)
  Zone 30:               x >= 90   (30 yards)
  Zone 33:               x >= 87   (33 yards)
  Zone 35:               x >= 85   (35 yards)
  Zone 40 (final third): x >= 80   (40 yards)

For each zone we also split by attack intensity:
  - "Fast attack": 3+ events within 5 seconds in the zone (counter-attack / quick build-up)
  - "Slow attack": fewer events, slow possession
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from statsbombpy import sb
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Pitch geometry
# ---------------------------------------------------------------------------
PITCH_LENGTH = 120
PITCH_WIDTH = 80

# Zone definitions: (name, x_threshold, y_min, y_max)
# y bounds widen as we move further from goal (the pitch is open)
ZONES = [
    ("18yd (box)",  102, 18, 62),   # Standard penalty box
    ("22yd",         98, 14, 66),
    ("25yd",         95, 10, 70),
    ("28yd",         92,  6, 74),
    ("30yd",         90,  2, 78),
    ("33yd",         87,  0, 80),
    ("35yd",         85,  0, 80),
    ("40yd (third)", 80,  0, 80),
]


def in_zone(location, x_threshold, y_min, y_max) -> bool:
    """Check if [x, y] is inside a zone."""
    if not isinstance(location, (list, np.ndarray)) or len(location) < 2:
        return False
    x, y = float(location[0]), float(location[1])
    return x >= x_threshold and y_min <= y <= y_max


def timestamp_to_seconds(timestamp: str, period: int) -> float:
    """Convert StatsBomb timestamp + period to absolute match seconds."""
    if pd.isna(timestamp):
        return 0.0
    parts = timestamp.split(":")
    period_seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    period_offsets = {1: 0, 2: 2700, 3: 5400, 4: 6300}
    return period_offsets.get(period, 0) + period_seconds


# ---------------------------------------------------------------------------
# Event types to exclude (not part of active attack)
# ---------------------------------------------------------------------------
EXCLUDED_TYPES = {
    "Goal Keeper", "Starting XI", "Half Start", "Half End",
    "Substitution", "Tactical Shift", "Injury Stoppage", "Referee Ball-Drop",
}

DEAD_BALL_PATTERNS = {"From Goal Kick", "From Keeper"}


# ---------------------------------------------------------------------------
# Episode extraction per zone
# ---------------------------------------------------------------------------
@dataclass
class ZoneEpisode:
    """An attacking episode where the ball enters a distance zone."""
    match_id: int
    zone_name: str
    attacking_team: str
    period: int
    start_seconds: float
    end_seconds: float
    duration: float
    start_minute: int
    num_events: int
    events_in_first_5s: int      # Events within first 5 seconds (intensity proxy)
    is_fast_attack: bool         # 3+ events in first 5 seconds
    ended_in_goal: bool
    time_to_goal: Optional[float]
    goal_xg: Optional[float]
    end_reason: str


def extract_zone_episodes(
    events: pd.DataFrame,
    match_id: int,
    x_threshold: float,
    y_min: float,
    y_max: float,
    zone_name: str,
) -> list[ZoneEpisode]:
    """Extract attacking episodes for a specific zone."""
    episodes = []
    events = events.sort_values(["period", "timestamp"]).reset_index(drop=True)

    teams = events["team"].dropna().unique()

    # Pre-process events
    ev_list = []
    for _, e in events.iterrows():
        loc = e.get("location")
        ev_list.append({
            "match_seconds": timestamp_to_seconds(e["timestamp"], e["period"]),
            "period": e["period"],
            "minute": e["minute"],
            "type": e["type"],
            "team": e["team"],
            "location": loc,
            "in_zone": in_zone(loc, x_threshold, y_min, y_max) if isinstance(loc, (list, np.ndarray)) else False,
            "possession_team": e.get("possession_team", ""),
            "shot_outcome": e.get("shot_outcome"),
            "shot_xg": e.get("shot_statsbomb_xg"),
            "play_pattern": e.get("play_pattern", ""),
        })

    i = 0
    while i < len(ev_list):
        ev = ev_list[i]

        # Episode starts when an attacking event is inside the zone
        if (ev["in_zone"]
                and ev["type"] not in EXCLUDED_TYPES
                and ev["team"] == ev["possession_team"]
                and ev["play_pattern"] not in DEAD_BALL_PATTERNS):

            attacking_team = ev["team"]
            other_teams = [t for t in teams if t != attacking_team]
            defending_team = other_teams[0] if other_teams else "Unknown"

            ep_start = ev["match_seconds"]
            ep_period = ev["period"]
            ep_events = [ev]
            ep_end = ev["match_seconds"]
            ended_in_goal = False
            goal_time = None
            goal_xg = None
            end_reason = "unknown"

            j = i + 1
            while j < len(ev_list):
                nev = ev_list[j]

                # GK action by defending team = attack over
                if nev["type"] == "Goal Keeper" and nev["team"] == defending_team:
                    ep_end = nev["match_seconds"]
                    end_reason = "goalkeeper"
                    break

                if nev["type"] in EXCLUDED_TYPES:
                    j += 1
                    continue

                # Period change
                if nev["period"] != ep_period:
                    end_reason = "period_end"
                    break

                # Time gap > 20s = attack over
                if nev["match_seconds"] - ep_end > 20.0:
                    end_reason = "time_gap"
                    break

                # Goal by attacking team
                if (nev["type"] == "Shot"
                        and nev["shot_outcome"] == "Goal"
                        and nev["team"] == attacking_team):
                    ep_events.append(nev)
                    ep_end = nev["match_seconds"]
                    ended_in_goal = True
                    goal_time = nev["match_seconds"]
                    goal_xg = float(nev["shot_xg"]) if pd.notna(nev["shot_xg"]) else None
                    end_reason = "goal"
                    break

                # Possession change
                if nev["possession_team"] == defending_team:
                    ep_end = nev["match_seconds"]
                    end_reason = "possession_change"
                    break

                # Ball left the zone AND left the final third (x < 80)
                # If ball is still in final third, attack may continue
                if nev["team"] == attacking_team and not nev["in_zone"]:
                    loc = nev["location"]
                    if isinstance(loc, (list, np.ndarray)) and float(loc[0]) < 75:
                        end_reason = "ball_retreated"
                        ep_end = nev["match_seconds"]
                        break

                # Shot not goal
                if nev["type"] == "Shot" and nev["team"] == attacking_team:
                    ep_events.append(nev)
                    ep_end = nev["match_seconds"]
                    outcome = nev["shot_outcome"]
                    if outcome in ("Saved", "Saved Off Target", "Saved to Post"):
                        end_reason = "save"
                        break
                    elif outcome in ("Off T", "Wayward", "Off Target"):
                        end_reason = "shot_off_target"
                        break
                    elif outcome == "Blocked":
                        j += 1
                        continue
                    elif outcome == "Post":
                        j += 1
                        continue

                # Clearance
                if nev["type"] == "Clearance" and nev["team"] == defending_team:
                    ep_end = nev["match_seconds"]
                    end_reason = "clearance"
                    break

                # Foul / Offside
                if nev["type"] in ("Foul Committed", "Foul Won"):
                    ep_end = nev["match_seconds"]
                    end_reason = "foul"
                    break
                if nev["type"] == "Offside":
                    ep_end = nev["match_seconds"]
                    end_reason = "offside"
                    break

                # Still in the zone or nearby
                if nev["team"] == attacking_team:
                    ep_events.append(nev)
                    ep_end = nev["match_seconds"]

                j += 1
            else:
                end_reason = "match_end"

            duration = ep_end - ep_start

            # Count events in first 5 seconds (attack intensity)
            events_in_5s = sum(
                1 for e in ep_events
                if e["match_seconds"] - ep_start <= 5.0
            )
            is_fast = events_in_5s >= 3

            time_to_goal = (goal_time - ep_start) if goal_time else None

            episodes.append(ZoneEpisode(
                match_id=match_id,
                zone_name=zone_name,
                attacking_team=attacking_team,
                period=ep_period,
                start_seconds=ep_start,
                end_seconds=ep_end,
                duration=duration,
                start_minute=ev["minute"],
                num_events=len(ep_events),
                events_in_first_5s=events_in_5s,
                is_fast_attack=is_fast,
                ended_in_goal=ended_in_goal,
                time_to_goal=time_to_goal,
                goal_xg=goal_xg,
                end_reason=end_reason,
            ))

            i = j + 1
        else:
            i += 1

    return episodes


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------
def process_all(competitions: list[tuple]) -> dict[str, list[ZoneEpisode]]:
    """Process all competitions for all zones. Returns dict: zone_name -> episodes."""
    # Collect all match IDs and events first
    all_match_events = {}

    for name, comp_id, season_id in competitions:
        print(f"\nLoading: {name}")
        matches = sb.matches(competition_id=comp_id, season_id=season_id)
        for i, (_, match) in enumerate(matches.iterrows()):
            mid = match["match_id"]
            home = match["home_team"]
            away = match["away_team"]
            score = f'{match.get("home_score", "?")} - {match.get("away_score", "?")}'
            print(f"  [{i+1}/{len(matches)}] {home} {score} {away}...", end=" ", flush=True)
            try:
                events = sb.events(match_id=mid)
                all_match_events[mid] = events
                print("OK")
            except Exception as e:
                print(f"ERROR: {e}")

    print(f"\nTotal matches loaded: {len(all_match_events)}")

    # Now process each zone across all matches
    zone_episodes = {}

    for zone_name, x_thresh, y_min, y_max in ZONES:
        print(f"\nProcessing zone: {zone_name} (x >= {x_thresh})...", end=" ", flush=True)
        episodes = []
        for mid, events in all_match_events.items():
            eps = extract_zone_episodes(events, mid, x_thresh, y_min, y_max, zone_name)
            episodes.extend(eps)
        goal_count = sum(1 for e in episodes if e.ended_in_goal)
        print(f"{len(episodes)} episodes, {goal_count} goals")
        zone_episodes[zone_name] = episodes

    return zone_episodes


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def generate_report(zone_episodes: dict[str, list[ZoneEpisode]]) -> str:
    lines = []
    lines.append("=" * 100)
    lines.append("  ALGOBALL — MULTI-ZONE DISTANCE ANALYSIS")
    lines.append("  Finding the sweet spot: lead time vs. precision at different distances from goal")
    lines.append("=" * 100)

    # Summary table header
    lines.append(f"\n  {'Zone':<16} {'Episodes':>8} {'Goals':>6} {'Precision':>10} "
                 f"{'Med Lead':>9} {'Mean Lead':>10} {'>3s':>8} {'>5s':>8} "
                 f"{'Fast Atk':>9} {'Fast Prec':>10}")
    lines.append("  " + "─" * 96)

    for zone_name, x_thresh, y_min, y_max in ZONES:
        episodes = zone_episodes[zone_name]
        total = len(episodes)
        if total == 0:
            continue

        goals = [e for e in episodes if e.ended_in_goal]
        precision = len(goals) / total * 100

        ttg = [e.time_to_goal for e in goals if e.time_to_goal is not None]
        med_lead = np.median(ttg) if ttg else 0
        mean_lead = np.mean(ttg) if ttg else 0
        over_3 = sum(1 for t in ttg if t > 3)
        over_5 = sum(1 for t in ttg if t > 5)
        pct_3 = f"{over_3}/{len(ttg)}" if ttg else "0/0"
        pct_5 = f"{over_5}/{len(ttg)}" if ttg else "0/0"

        # Fast attack subset
        fast_eps = [e for e in episodes if e.is_fast_attack]
        fast_goals = [e for e in fast_eps if e.ended_in_goal]
        fast_prec = len(fast_goals) / len(fast_eps) * 100 if fast_eps else 0

        lines.append(f"  {zone_name:<16} {total:>8} {len(goals):>6} {precision:>9.2f}% "
                     f"{med_lead:>8.1f}s {mean_lead:>9.1f}s {pct_3:>8} {pct_5:>8} "
                     f"{len(fast_eps):>9} {fast_prec:>9.2f}%")

    # Detailed breakdown per zone
    for zone_name, x_thresh, y_min, y_max in ZONES:
        episodes = zone_episodes[zone_name]
        total = len(episodes)
        if total == 0:
            continue

        goals = [e for e in episodes if e.ended_in_goal]
        no_goals = [e for e in episodes if not e.ended_in_goal]
        ttg = [e.time_to_goal for e in goals if e.time_to_goal is not None]

        lines.append(f"\n\n  {'━' * 96}")
        lines.append(f"  ZONE: {zone_name} (x >= {x_thresh}, {PITCH_LENGTH - x_thresh} yards from goal)")
        lines.append(f"  {'━' * 96}")

        lines.append(f"    Total episodes:            {total}")
        lines.append(f"    Goals:                     {len(goals)} ({len(goals)/total*100:.2f}%)")
        lines.append(f"    False alarm ratio:          1 goal per {total/len(goals):.0f} episodes" if goals else "    No goals")

        if ttg:
            lines.append(f"\n    Time to goal distribution:")
            lines.append(f"      Mean:   {np.mean(ttg):.1f}s")
            lines.append(f"      Median: {np.median(ttg):.1f}s")
            lines.append(f"      Std:    {np.std(ttg):.1f}s")
            lines.append(f"      Min:    {np.min(ttg):.1f}s")
            lines.append(f"      Max:    {np.max(ttg):.1f}s")
            lines.append(f"\n      Lead time buckets:")
            for sec in [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]:
                count = sum(1 for t in ttg if t > sec)
                pct = count / len(ttg) * 100
                lines.append(f"        > {sec:>2}s:  {count:>4} / {len(ttg)} ({pct:.1f}%)")

        # Duration
        all_dur = [e.duration for e in episodes]
        goal_dur = [e.duration for e in goals]
        lines.append(f"\n    Episode duration:")
        lines.append(f"      All:   mean={np.mean(all_dur):.1f}s, median={np.median(all_dur):.1f}s")
        if goal_dur:
            lines.append(f"      Goals: mean={np.mean(goal_dur):.1f}s, median={np.median(goal_dur):.1f}s")

        # Fast vs slow attacks
        fast = [e for e in episodes if e.is_fast_attack]
        slow = [e for e in episodes if not e.is_fast_attack]
        fast_goals = [e for e in fast if e.ended_in_goal]
        slow_goals = [e for e in slow if e.ended_in_goal]

        lines.append(f"\n    Attack intensity split (3+ events in first 5s = fast):")
        if fast:
            fast_ttg = [e.time_to_goal for e in fast_goals if e.time_to_goal is not None]
            fast_over3 = sum(1 for t in fast_ttg if t > 3) if fast_ttg else 0
            lines.append(f"      Fast attacks: {len(fast)} episodes, {len(fast_goals)} goals "
                         f"({len(fast_goals)/len(fast)*100:.2f}%), "
                         f"med lead={np.median(fast_ttg):.1f}s, >3s={fast_over3}" if fast_ttg else
                         f"      Fast attacks: {len(fast)} episodes, {len(fast_goals)} goals")
        if slow:
            slow_ttg = [e.time_to_goal for e in slow_goals if e.time_to_goal is not None]
            slow_over3 = sum(1 for t in slow_ttg if t > 3) if slow_ttg else 0
            lines.append(f"      Slow attacks: {len(slow)} episodes, {len(slow_goals)} goals "
                         f"({len(slow_goals)/len(slow)*100:.2f}%), "
                         f"med lead={np.median(slow_ttg):.1f}s, >3s={slow_over3}" if slow_ttg else
                         f"      Slow attacks: {len(slow)} episodes, {len(slow_goals)} goals")

        # End reasons
        end_reasons = pd.Series([e.end_reason for e in episodes]).value_counts()
        lines.append(f"\n    End reasons:")
        for reason, count in end_reasons.head(8).items():
            lines.append(f"      {reason:25s}: {count:5d} ({count/total*100:.1f}%)")

    # STRATEGY VIABILITY COMPARISON
    lines.append(f"\n\n  {'=' * 96}")
    lines.append(f"  STRATEGY VIABILITY COMPARISON ACROSS ZONES")
    lines.append(f"  {'=' * 96}")
    lines.append(f"\n  Assumptions: 8% avg price jump on goal, 1.75% round-trip cost")
    lines.append(f"  Polymarket order delay: 3 seconds")
    lines.append(f"\n  {'Zone':<16} {'Trades':>7} {'Goals':>6} {'Tradeable':>10} "
                 f"{'Win Rate':>9} {'EV/100':>10} {'Verdict':>12}")
    lines.append("  " + "─" * 76)

    for zone_name, x_thresh, y_min, y_max in ZONES:
        episodes = zone_episodes[zone_name]
        total = len(episodes)
        if total == 0:
            continue

        goals = [e for e in episodes if e.ended_in_goal]
        ttg = [e.time_to_goal for e in goals if e.time_to_goal is not None]
        tradeable = sum(1 for t in ttg if t > 3) if ttg else 0

        win_rate = tradeable / total * 100 if total > 0 else 0
        # EV per 100 trades: (wins * 8%) - (100 * 1.75%)
        ev_100 = (tradeable / total * 100 * 0.08 - 100 * 0.0175) * 100 if total > 0 else 0

        verdict = "PROFITABLE" if ev_100 > 0 else "UNPROFITABLE"

        lines.append(f"  {zone_name:<16} {total:>7} {len(goals):>6} {tradeable:>10} "
                     f"{win_rate:>8.3f}% {ev_100:>9.1f}% {verdict:>12}")

    # Fast attack only viability
    lines.append(f"\n  FAST ATTACKS ONLY (3+ events in first 5s):")
    lines.append(f"\n  {'Zone':<16} {'Trades':>7} {'Goals':>6} {'Tradeable':>10} "
                 f"{'Win Rate':>9} {'EV/100':>10} {'Verdict':>12}")
    lines.append("  " + "─" * 76)

    for zone_name, x_thresh, y_min, y_max in ZONES:
        episodes = [e for e in zone_episodes[zone_name] if e.is_fast_attack]
        total = len(episodes)
        if total == 0:
            continue

        goals = [e for e in episodes if e.ended_in_goal]
        ttg = [e.time_to_goal for e in goals if e.time_to_goal is not None]
        tradeable = sum(1 for t in ttg if t > 3) if ttg else 0

        win_rate = tradeable / total * 100 if total > 0 else 0
        ev_100 = (tradeable / total * 100 * 0.08 - 100 * 0.0175) * 100 if total > 0 else 0

        verdict = "PROFITABLE" if ev_100 > 0 else "UNPROFITABLE"

        lines.append(f"  {zone_name:<16} {total:>7} {len(goals):>6} {tradeable:>10} "
                     f"{win_rate:>8.3f}% {ev_100:>9.1f}% {verdict:>12}")

    lines.append(f"\n{'=' * 100}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Multi-Zone Distance Analysis")
    print("=" * 60)

    competitions = [
        ("UEFA Euro 2024", 55, 282),
        ("FIFA World Cup 2022", 43, 106),
        ("La Liga 2020/2021", 11, 90),
        ("La Liga 2019/2020", 11, 42),
    ]

    zone_episodes = process_all(competitions)

    report = generate_report(zone_episodes)
    print(report)

    with open("zone_analysis_report.txt", "w") as f:
        f.write(report)
    print(f"\nReport saved to: zone_analysis_report.txt")

    # Save CSV with all episodes
    rows = []
    for zone_name, episodes in zone_episodes.items():
        for ep in episodes:
            rows.append({
                "zone": ep.zone_name,
                "match_id": ep.match_id,
                "attacking_team": ep.attacking_team,
                "period": ep.period,
                "start_minute": ep.start_minute,
                "start_seconds": ep.start_seconds,
                "duration": ep.duration,
                "num_events": ep.num_events,
                "events_in_first_5s": ep.events_in_first_5s,
                "is_fast_attack": ep.is_fast_attack,
                "ended_in_goal": ep.ended_in_goal,
                "time_to_goal": ep.time_to_goal,
                "goal_xg": ep.goal_xg,
                "end_reason": ep.end_reason,
            })
    pd.DataFrame(rows).to_csv("zone_episodes.csv", index=False)
    print("Episode data saved to: zone_episodes.csv")
