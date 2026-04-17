"""
AlgoBall — Ball-in-Box Episode Analysis
========================================
Detect "attacking ball-in-box" episodes from StatsBomb event data.

An episode = a continuous sequence where the ball is inside the opponent's
penalty area during an attacking play (NOT goalkeeper possession, NOT
goal kicks, NOT defending team clearances).

For each episode, we measure:
- Duration (how long the ball stays in the box)
- Whether a goal was scored
- Time from episode START to goal (the lead time a bot would have)
- What ended the episode (goal, save, clearance, ball left box, etc.)
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from statsbombpy import sb
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Pitch geometry (StatsBomb: 120 x 80 yard pitch)
# ---------------------------------------------------------------------------
PENALTY_BOX_X = 102       # 18 yards from goal line
PENALTY_BOX_Y_MIN = 18
PENALTY_BOX_Y_MAX = 62


def is_in_penalty_box(location) -> bool:
    """Check if [x, y] is inside the penalty area."""
    if not isinstance(location, (list, np.ndarray)) or len(location) < 2:
        return False
    x, y = float(location[0]), float(location[1])
    return x >= PENALTY_BOX_X and PENALTY_BOX_Y_MIN <= y <= PENALTY_BOX_Y_MAX


def timestamp_to_seconds(timestamp: str, period: int) -> float:
    """Convert StatsBomb timestamp + period to absolute match seconds."""
    if pd.isna(timestamp):
        return 0.0
    parts = timestamp.split(":")
    period_seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    period_offsets = {1: 0, 2: 2700, 3: 5400, 4: 6300}
    return period_offsets.get(period, 0) + period_seconds


# ---------------------------------------------------------------------------
# Event types to EXCLUDE from attacking ball-in-box
# (these are defensive / dead-ball situations where ball is in box but
#  not an active attacking threat)
# ---------------------------------------------------------------------------
EXCLUDED_EVENT_TYPES = {
    "Goal Keeper",       # GK holding, punching, collecting — not an attack
    "Starting XI",
    "Half Start",
    "Half End",
    "Substitution",
    "Tactical Shift",
    "Injury Stoppage",
    "Referee Ball-Drop",
}

# These are GK-specific actions that mean the attack is OVER
GK_ENDING_TYPES = {"Goal Keeper"}

# Event types that signal the ball is leaving the box / attack ended
ATTACK_ENDING_OUTCOMES = {
    "clearance",       # Ball cleared out
    "block",           # Shot blocked out of box
    "goal_kick",       # Play stopped for goal kick
    "keeper_collect",  # GK collected
}


@dataclass
class BallInBoxEpisode:
    """A single episode where the ball is in the penalty box during an attack."""
    match_id: int
    attacking_team: str
    defending_team: str
    period: int

    # Timing
    start_seconds: float        # Match second when ball entered box
    end_seconds: float          # Match second when ball left box / play stopped
    duration: float             # Episode duration in seconds
    start_minute: int
    start_second: int

    # Events during episode
    num_events: int             # Number of events while ball was in box
    event_types: list           # Types of events during episode

    # Outcome
    ended_in_goal: bool
    goal_seconds: Optional[float] = None   # Match second of goal (if scored)
    time_to_goal: Optional[float] = None   # Seconds from episode start to goal
    goal_player: Optional[str] = None
    goal_xg: Optional[float] = None

    # How the episode ended
    end_reason: str = ""        # "goal", "save", "clearance", "ball_left_box", "foul", etc.


def extract_ball_in_box_episodes(events: pd.DataFrame, match_id: int) -> list[BallInBoxEpisode]:
    """
    Extract all attacking ball-in-box episodes from a match.

    Logic:
    - Walk through events chronologically
    - When an attacking event occurs inside the penalty box, start an episode
    - The episode continues as long as subsequent events stay in/near the box
      and the same team maintains attacking possession
    - The episode ends when:
        a) The ball leaves the box (event location outside box)
        b) Possession changes to the defending team
        c) A goalkeeper action by the defending team (save, collect, punch)
        d) A goal is scored
        e) Play is stopped (foul, offside, half end)
        f) Gap > 15 seconds between events (play moved elsewhere)
    """
    episodes = []

    # Sort events by timestamp
    events = events.sort_values(["period", "timestamp"]).reset_index(drop=True)

    # Pre-compute match seconds and box status for every event
    events_data = []
    for _, e in events.iterrows():
        loc = e.get("location")
        in_box = is_in_penalty_box(loc) if isinstance(loc, (list, np.ndarray)) else False
        match_secs = timestamp_to_seconds(e["timestamp"], e["period"])

        events_data.append({
            "idx": _,
            "match_seconds": match_secs,
            "period": e["period"],
            "minute": e["minute"],
            "second": e["second"],
            "timestamp": e["timestamp"],
            "type": e["type"],
            "team": e["team"],
            "player": e.get("player", ""),
            "location": loc,
            "in_box": in_box,
            "possession_team": e.get("possession_team", ""),
            "shot_outcome": e.get("shot_outcome"),
            "shot_xg": e.get("shot_statsbomb_xg"),
            "pass_outcome": e.get("pass_outcome"),
            "play_pattern": e.get("play_pattern", ""),
        })

    # Identify all teams
    teams = events["team"].dropna().unique()

    # Walk through events and detect episodes
    i = 0
    while i < len(events_data):
        ev = events_data[i]

        # Skip non-attacking events
        if ev["type"] in EXCLUDED_EVENT_TYPES:
            i += 1
            continue

        # EPISODE START: attacking event inside the penalty box
        # The event must be by the team that is attacking (possession_team)
        # and inside the opponent's box
        if (ev["in_box"]
                and ev["type"] not in EXCLUDED_EVENT_TYPES
                and ev["team"] == ev["possession_team"]
                and ev["play_pattern"] not in ("From Goal Kick", "From Keeper")):

            attacking_team = ev["team"]
            # Defending team is the other team
            other_teams = [t for t in teams if t != attacking_team]
            defending_team = other_teams[0] if other_teams else "Unknown"

            episode_start = ev["match_seconds"]
            episode_period = ev["period"]
            episode_events = [ev]
            episode_end = ev["match_seconds"]
            ended_in_goal = False
            goal_seconds = None
            goal_player = None
            goal_xg = None
            end_reason = "unknown"

            # Walk forward to find the end of this episode
            j = i + 1
            while j < len(events_data):
                next_ev = events_data[j]

                # Skip excluded event types
                if next_ev["type"] in EXCLUDED_EVENT_TYPES:
                    # If it's a GK action by the defending team, the episode ends
                    if next_ev["team"] == defending_team and next_ev["type"] == "Goal Keeper":
                        episode_end = next_ev["match_seconds"]
                        end_reason = "goalkeeper"
                        break
                    j += 1
                    continue

                # Different period = episode over
                if next_ev["period"] != episode_period:
                    end_reason = "period_end"
                    break

                # Time gap > 15s = play moved elsewhere
                if next_ev["match_seconds"] - episode_end > 15.0:
                    end_reason = "time_gap"
                    break

                # Check if this event is a GOAL
                if (next_ev["type"] == "Shot"
                        and next_ev["shot_outcome"] == "Goal"
                        and next_ev["team"] == attacking_team):
                    episode_events.append(next_ev)
                    episode_end = next_ev["match_seconds"]
                    ended_in_goal = True
                    goal_seconds = next_ev["match_seconds"]
                    goal_player = next_ev["player"]
                    goal_xg = float(next_ev["shot_xg"]) if pd.notna(next_ev["shot_xg"]) else None
                    end_reason = "goal"
                    break

                # Possession changed to defending team
                if next_ev["possession_team"] == defending_team:
                    end_reason = "possession_change"
                    episode_end = next_ev["match_seconds"]
                    break

                # Ball left the box (attacking event outside box)
                if next_ev["team"] == attacking_team and not next_ev["in_box"]:
                    # Check if it's just a pass/carry that goes back into box
                    # Allow one event outside the box before declaring episode over
                    # Look ahead one more event
                    if j + 1 < len(events_data):
                        lookahead = events_data[j + 1]
                        if (lookahead["in_box"]
                                and lookahead["team"] == attacking_team
                                and lookahead["match_seconds"] - next_ev["match_seconds"] < 3.0):
                            # Ball briefly left but came back — continue episode
                            episode_events.append(next_ev)
                            episode_end = next_ev["match_seconds"]
                            j += 1
                            continue

                    end_reason = "ball_left_box"
                    episode_end = next_ev["match_seconds"]
                    break

                # Shot that's not a goal (saved, blocked, off target)
                if next_ev["type"] == "Shot" and next_ev["team"] == attacking_team:
                    episode_events.append(next_ev)
                    episode_end = next_ev["match_seconds"]
                    outcome = next_ev["shot_outcome"]
                    if outcome in ("Saved", "Saved Off Target", "Saved to Post"):
                        end_reason = "save"
                        break
                    elif outcome in ("Blocked"):
                        # Blocked shot — might stay in box, check next event
                        j += 1
                        continue
                    elif outcome in ("Off T", "Wayward", "Off Target"):
                        end_reason = "shot_off_target"
                        break
                    elif outcome == "Post":
                        end_reason = "hit_post"
                        # Ball might stay in play — continue
                        j += 1
                        continue

                # Clearance by defending team
                if next_ev["type"] == "Clearance" and next_ev["team"] == defending_team:
                    episode_end = next_ev["match_seconds"]
                    end_reason = "clearance"
                    break

                # Foul
                if next_ev["type"] in ("Foul Committed", "Foul Won"):
                    episode_end = next_ev["match_seconds"]
                    end_reason = "foul"
                    break

                # Offside
                if next_ev["type"] == "Offside":
                    episode_end = next_ev["match_seconds"]
                    end_reason = "offside"
                    break

                # Event is still in the box by the attacking team — continue
                if next_ev["in_box"] and next_ev["team"] == attacking_team:
                    episode_events.append(next_ev)
                    episode_end = next_ev["match_seconds"]

                j += 1
            else:
                end_reason = "match_end"

            # Build the episode
            duration = episode_end - episode_start
            time_to_goal = (goal_seconds - episode_start) if goal_seconds else None
            event_types = [e["type"] for e in episode_events]

            episode = BallInBoxEpisode(
                match_id=match_id,
                attacking_team=attacking_team,
                defending_team=defending_team,
                period=episode_period,
                start_seconds=episode_start,
                end_seconds=episode_end,
                duration=duration,
                start_minute=ev["minute"],
                start_second=ev["second"],
                num_events=len(episode_events),
                event_types=event_types,
                ended_in_goal=ended_in_goal,
                goal_seconds=goal_seconds,
                time_to_goal=time_to_goal,
                goal_player=goal_player,
                goal_xg=goal_xg,
                end_reason=end_reason,
            )
            episodes.append(episode)

            # Skip past the events we already consumed
            i = j + 1
        else:
            i += 1

    return episodes


# ---------------------------------------------------------------------------
# Multi-match processing
# ---------------------------------------------------------------------------
def process_competition(competition_id: int, season_id: int, max_matches: int = None):
    """Process all matches in a competition and extract ball-in-box episodes."""
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    if max_matches:
        matches = matches.head(max_matches)

    all_episodes = []

    for i, (_, match) in enumerate(matches.iterrows()):
        match_id = match["match_id"]
        home = match["home_team"]
        away = match["away_team"]
        score = f'{match.get("home_score", "?")} - {match.get("away_score", "?")}'

        print(f"  [{i+1}/{len(matches)}] {home} {score} {away}...", end=" ", flush=True)

        try:
            events = sb.events(match_id=match_id)
            episodes = extract_ball_in_box_episodes(events, match_id)
            goal_eps = sum(1 for e in episodes if e.ended_in_goal)
            print(f"episodes={len(episodes)}, goals={goal_eps}")
            all_episodes.extend(episodes)
        except Exception as e:
            print(f"ERROR: {e}")

    return all_episodes


# ---------------------------------------------------------------------------
# Analysis and reporting
# ---------------------------------------------------------------------------
def generate_report(episodes: list[BallInBoxEpisode]) -> str:
    """Generate comprehensive analysis of ball-in-box episodes."""
    lines = []
    lines.append("=" * 80)
    lines.append("  ALGOBALL — BALL-IN-BOX EPISODE ANALYSIS")
    lines.append("=" * 80)

    total = len(episodes)
    goals = [e for e in episodes if e.ended_in_goal]
    no_goals = [e for e in episodes if not e.ended_in_goal]

    lines.append(f"\n  Total ball-in-box episodes:   {total}")
    lines.append(f"  Episodes ending in goal:      {len(goals)} ({len(goals)/total*100:.1f}%)")
    lines.append(f"  Episodes WITHOUT goal:        {len(no_goals)} ({len(no_goals)/total*100:.1f}%)")
    lines.append(f"\n  => Precision (goal rate):     {len(goals)/total*100:.2f}%")
    lines.append(f"  => For every goal episode, there are {len(no_goals)/len(goals):.1f} false alarms" if goals else "")

    # Duration analysis
    lines.append(f"\n  {'─' * 70}")
    lines.append(f"  EPISODE DURATION")
    lines.append(f"  {'─' * 70}")

    all_durations = [e.duration for e in episodes]
    goal_durations = [e.duration for e in goals]
    no_goal_durations = [e.duration for e in no_goals]

    lines.append(f"\n  All episodes:")
    lines.append(f"    Mean duration:   {np.mean(all_durations):.1f}s")
    lines.append(f"    Median duration: {np.median(all_durations):.1f}s")

    if goal_durations:
        lines.append(f"\n  Goal episodes:")
        lines.append(f"    Mean duration:   {np.mean(goal_durations):.1f}s")
        lines.append(f"    Median duration: {np.median(goal_durations):.1f}s")

    if no_goal_durations:
        lines.append(f"\n  Non-goal episodes:")
        lines.append(f"    Mean duration:   {np.mean(no_goal_durations):.1f}s")
        lines.append(f"    Median duration: {np.median(no_goal_durations):.1f}s")

    # TIME TO GOAL — the critical metric
    lines.append(f"\n  {'─' * 70}")
    lines.append(f"  TIME FROM BALL-ENTERS-BOX TO GOAL (the trading edge)")
    lines.append(f"  {'─' * 70}")

    if goals:
        time_to_goals = [e.time_to_goal for e in goals if e.time_to_goal is not None]

        if time_to_goals:
            lines.append(f"\n  Time from episode start to goal:")
            lines.append(f"    Mean:    {np.mean(time_to_goals):.1f}s")
            lines.append(f"    Median:  {np.median(time_to_goals):.1f}s")
            lines.append(f"    Min:     {np.min(time_to_goals):.1f}s")
            lines.append(f"    Max:     {np.max(time_to_goals):.1f}s")
            lines.append(f"    Std:     {np.std(time_to_goals):.1f}s")

            # Distribution buckets — critical for Polymarket's 3s delay
            for threshold in [1, 2, 3, 4, 5, 7, 10, 15, 20]:
                count = sum(1 for t in time_to_goals if t > threshold)
                pct = count / len(time_to_goals) * 100
                lines.append(f"    > {threshold:>2}s:   {count:>4} / {len(time_to_goals)} ({pct:.1f}%)")

    # End reason breakdown
    lines.append(f"\n  {'─' * 70}")
    lines.append(f"  HOW EPISODES END")
    lines.append(f"  {'─' * 70}")

    end_reasons = pd.Series([e.end_reason for e in episodes]).value_counts()
    for reason, count in end_reasons.items():
        pct = count / total * 100
        lines.append(f"    {reason:25s}: {count:5d} ({pct:.1f}%)")

    # Events per episode
    lines.append(f"\n  {'─' * 70}")
    lines.append(f"  EVENTS PER EPISODE")
    lines.append(f"  {'─' * 70}")

    all_event_counts = [e.num_events for e in episodes]
    goal_event_counts = [e.num_events for e in goals]

    lines.append(f"\n  All episodes:  mean={np.mean(all_event_counts):.1f}, "
                 f"median={np.median(all_event_counts):.0f}")
    if goal_event_counts:
        lines.append(f"  Goal episodes: mean={np.mean(goal_event_counts):.1f}, "
                     f"median={np.median(goal_event_counts):.0f}")

    # STRATEGY VIABILITY
    lines.append(f"\n  {'=' * 70}")
    lines.append(f"  STRATEGY VIABILITY: BUY WHEN BALL ENTERS BOX")
    lines.append(f"  {'=' * 70}")

    if goals and time_to_goals:
        tradeable = sum(1 for t in time_to_goals if t > 3)
        lines.append(f"\n  Total episodes (= total trades):     {total}")
        lines.append(f"  Episodes ending in goal:              {len(goals)}")
        lines.append(f"  Goals with >3s lead time:             {tradeable}")
        lines.append(f"  Goal rate (precision):                {len(goals)/total*100:.2f}%")
        lines.append(f"  Tradeable goal rate (>3s lead):       {tradeable/total*100:.2f}%")

        lines.append(f"\n  Polymarket scenario (per 100 episodes):")
        goal_rate = len(goals) / total
        tradeable_rate = tradeable / total
        avg_price_jump = 0.08  # Assume 8% price jump on goal (conservative)
        trade_cost = 0.0175    # 1.75% total cost per round-trip trade

        profit_per_100 = (tradeable_rate * 100 * avg_price_jump) - (100 * trade_cost)
        lines.append(f"    Assuming {avg_price_jump*100:.0f}% avg price jump on goal")
        lines.append(f"    Assuming {trade_cost*100:.2f}% round-trip cost (fees + slippage)")
        lines.append(f"    Expected profit per 100 trades: {profit_per_100*100:.1f}% of position")
        lines.append(f"    Break-even requires price jump: {trade_cost/tradeable_rate*100:.1f}% per goal" if tradeable_rate > 0 else "")

    lines.append(f"\n{'=' * 80}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall — Ball-in-Box Episode Analysis")
    print("=" * 60)

    competitions = [
        ("UEFA Euro 2024", 55, 282),
        ("FIFA World Cup 2022", 43, 106),
        ("La Liga 2020/2021", 11, 90),
        ("La Liga 2019/2020", 11, 42),
    ]

    all_episodes = []

    for name, comp_id, season_id in competitions:
        print(f"\nProcessing: {name}")
        print("-" * 60)
        episodes = process_competition(comp_id, season_id)
        all_episodes.extend(episodes)

    # Generate report
    report = generate_report(all_episodes)
    print(report)

    # Save report
    with open("ball_in_box_report.txt", "w") as f:
        f.write(report)
    print(f"\nReport saved to: ball_in_box_report.txt")

    # Save raw episode data as CSV
    rows = []
    for ep in all_episodes:
        rows.append({
            "match_id": ep.match_id,
            "attacking_team": ep.attacking_team,
            "defending_team": ep.defending_team,
            "period": ep.period,
            "start_minute": ep.start_minute,
            "start_second": ep.start_second,
            "start_seconds": ep.start_seconds,
            "end_seconds": ep.end_seconds,
            "duration": ep.duration,
            "num_events": ep.num_events,
            "event_types": ",".join(ep.event_types),
            "ended_in_goal": ep.ended_in_goal,
            "time_to_goal": ep.time_to_goal,
            "goal_player": ep.goal_player,
            "goal_xg": ep.goal_xg,
            "end_reason": ep.end_reason,
        })
    df = pd.DataFrame(rows)
    df.to_csv("ball_in_box_episodes.csv", index=False)
    print(f"Episode data saved to: ball_in_box_episodes.csv")
