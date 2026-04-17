"""
AlgoBall Backtest Engine
========================
Phase 1: Analyze StatsBomb open data to determine whether attacking pressure
signals (ball in penalty area, carries into box, shots) can predict goals
with enough lead time to beat Polymarket's ~3-second order delay.

Key question: How many seconds before a goal does the first "dangerous signal"
appear, and how often do those signals lead to actual goals?
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from statsbombpy import sb
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Pitch geometry (StatsBomb coordinate system)
# ---------------------------------------------------------------------------
# StatsBomb uses a 120 x 80 yard pitch
# (0,0) = bottom-left of the attacking team's own goal
# (120,80) = top-right of the opponent's goal
# Penalty area: 18 yards from goal line, 18 yards either side of center
#   => x > 102, 18 < y < 62
PITCH_LENGTH = 120
PITCH_WIDTH = 80
PENALTY_BOX_X = 102       # x threshold for penalty area (18 yards from goal)
PENALTY_BOX_Y_MIN = 18    # y lower bound
PENALTY_BOX_Y_MAX = 62    # y upper bound
FINAL_THIRD_X = 80        # last third of the pitch (40 yards from goal)


def is_in_penalty_box(location: list) -> bool:
    """Check if a location [x, y] is inside the penalty area."""
    if not isinstance(location, (list, np.ndarray)) or len(location) < 2:
        return False
    x, y = location[0], location[1]
    return x >= PENALTY_BOX_X and PENALTY_BOX_Y_MIN <= y <= PENALTY_BOX_Y_MAX


def is_in_final_third(location: list) -> bool:
    """Check if a location [x, y] is in the attacking final third."""
    if not isinstance(location, (list, np.ndarray)) or len(location) < 2:
        return False
    return location[0] >= FINAL_THIRD_X


def timestamp_to_seconds(timestamp: str, period: int) -> float:
    """
    Convert StatsBomb timestamp (HH:MM:SS.mmm) + period to absolute match seconds.

    Period 1 = first half (0-45+ min)
    Period 2 = second half (45-90+ min)
    Period 3 = extra time first half
    Period 4 = extra time second half
    """
    if pd.isna(timestamp):
        return 0.0

    parts = timestamp.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])

    # Seconds within this period
    period_seconds = hours * 3600 + minutes * 60 + seconds

    # Add offset for each period (approximate standard lengths)
    period_offsets = {1: 0, 2: 2700, 3: 5400, 4: 6300}  # 0, 45min, 90min, 105min
    offset = period_offsets.get(period, 0)

    return offset + period_seconds


# ---------------------------------------------------------------------------
# Signal definitions — what counts as a "dangerous moment"
# ---------------------------------------------------------------------------
@dataclass
class DangerSignal:
    """A single detected dangerous moment."""
    match_seconds: float     # Absolute time in match (seconds)
    timestamp: str           # Original StatsBomb timestamp
    period: int              # Match period (1=first half, 2=second half)
    minute: int              # Match minute
    second: int              # Match second within minute
    signal_type: str         # Type of danger signal
    team: str                # Attacking team
    player: str              # Player involved
    location: list           # [x, y] on pitch
    xg: Optional[float]     # Expected goals (for shots only)
    event_id: str            # StatsBomb event ID


def extract_danger_signals(events: pd.DataFrame) -> list[DangerSignal]:
    """
    Extract all "dangerous moment" signals from a match's event data.

    Signals that indicate an attacking threat about to lead to a goal:
    1. SHOT_IN_BOX:    Any shot from inside the penalty area
    2. SHOT_HIGH_XG:   Any shot with xG >= 0.15 (regardless of location)
    3. CARRY_INTO_BOX: Ball carried into the penalty area from outside
    4. PASS_INTO_BOX:  Completed pass into the penalty area
    5. DRIBBLE_IN_BOX: Successful dribble inside the penalty area
    6. PRESSURE_IN_BOX: Pressing action in the opponent's penalty area
    """
    signals = []

    for _, event in events.iterrows():
        location = event.get("location")
        if not isinstance(location, (list, np.ndarray)) or len(location) < 2:
            continue

        match_secs = timestamp_to_seconds(event["timestamp"], event["period"])

        base = {
            "match_seconds": match_secs,
            "timestamp": event["timestamp"],
            "period": event["period"],
            "minute": event["minute"],
            "second": event["second"],
            "team": event["team"],
            "player": event.get("player", "Unknown"),
            "location": location,
            "xg": None,
            "event_id": event["id"],
        }

        event_type = event["type"]

        # --- SHOTS ---
        if event_type == "Shot":
            xg = event.get("shot_statsbomb_xg", 0)
            if pd.notna(xg):
                base["xg"] = float(xg)

            if is_in_penalty_box(location):
                signals.append(DangerSignal(**{**base, "signal_type": "SHOT_IN_BOX"}))
            elif pd.notna(xg) and float(xg) >= 0.15:
                signals.append(DangerSignal(**{**base, "signal_type": "SHOT_HIGH_XG"}))

        # --- CARRIES INTO BOX ---
        elif event_type == "Carry":
            end_loc = event.get("carry_end_location")
            if (isinstance(end_loc, (list, np.ndarray)) and len(end_loc) >= 2
                    and is_in_penalty_box(end_loc) and not is_in_penalty_box(location)):
                signals.append(DangerSignal(**{**base, "signal_type": "CARRY_INTO_BOX"}))

        # --- PASSES INTO BOX ---
        elif event_type == "Pass":
            end_loc = event.get("pass_end_location")
            outcome = event.get("pass_outcome")
            # Only completed passes (outcome is NaN for successful passes in StatsBomb)
            if (pd.isna(outcome)
                    and isinstance(end_loc, (list, np.ndarray)) and len(end_loc) >= 2
                    and is_in_penalty_box(end_loc) and not is_in_penalty_box(location)):
                signals.append(DangerSignal(**{**base, "signal_type": "PASS_INTO_BOX"}))

        # --- DRIBBLES IN BOX ---
        elif event_type == "Dribble":
            outcome = event.get("dribble_outcome")
            if outcome == "Complete" and is_in_penalty_box(location):
                signals.append(DangerSignal(**{**base, "signal_type": "DRIBBLE_IN_BOX"}))

    return signals


# ---------------------------------------------------------------------------
# Goal extraction
# ---------------------------------------------------------------------------
@dataclass
class Goal:
    """A goal scored in the match."""
    match_seconds: float
    timestamp: str
    period: int
    minute: int
    second: int
    team: str
    player: str
    location: list
    xg: float
    shot_type: str       # Normal, Penalty, Free Kick, etc.
    event_id: str


def extract_goals(events: pd.DataFrame) -> list[Goal]:
    """Extract all goals from match events."""
    goals = []
    goal_events = events[(events["type"] == "Shot") & (events["shot_outcome"] == "Goal")]

    for _, g in goal_events.iterrows():
        goals.append(Goal(
            match_seconds=timestamp_to_seconds(g["timestamp"], g["period"]),
            timestamp=g["timestamp"],
            period=g["period"],
            minute=g["minute"],
            second=g["second"],
            team=g["team"],
            player=g.get("player", "Unknown"),
            location=g.get("location", []),
            xg=float(g.get("shot_statsbomb_xg", 0)),
            shot_type=g.get("shot_type", "Unknown"),
            event_id=g["id"],
        ))

    return goals


# ---------------------------------------------------------------------------
# Core analysis: signal → goal timing
# ---------------------------------------------------------------------------
@dataclass
class GoalAnalysis:
    """Analysis of signals leading up to a goal."""
    goal: Goal
    signals_before: list[DangerSignal]  # Signals by the scoring team in the window
    first_signal_lead_time: float       # Seconds between first signal and goal
    last_signal_lead_time: float        # Seconds between last signal and goal
    num_signals: int                    # Number of danger signals in the window
    signal_types: list[str]             # Types of signals detected


def analyze_goals(
    goals: list[Goal],
    signals: list[DangerSignal],
    window_seconds: float = 30.0,
    min_lead_time: float = 0.0,
) -> list[GoalAnalysis]:
    """
    For each goal, look backward within `window_seconds` and find danger signals
    from the same team.

    Args:
        goals: List of goals in the match
        signals: List of danger signals in the match
        window_seconds: How far back to look for signals (default 30s)
        min_lead_time: Minimum seconds before goal for a signal to count
                       (the goal shot itself has lead_time=0, so we can exclude it)

    Returns:
        List of GoalAnalysis objects
    """
    analyses = []

    for goal in goals:
        # Find signals from the same team in the time window before the goal
        relevant_signals = [
            s for s in signals
            if s.team == goal.team
            and (goal.match_seconds - window_seconds) <= s.match_seconds < (goal.match_seconds - min_lead_time)
        ]

        # Sort by time (earliest first)
        relevant_signals.sort(key=lambda s: s.match_seconds)

        if relevant_signals:
            first_lead = goal.match_seconds - relevant_signals[0].match_seconds
            last_lead = goal.match_seconds - relevant_signals[-1].match_seconds
        else:
            first_lead = 0.0
            last_lead = 0.0

        analyses.append(GoalAnalysis(
            goal=goal,
            signals_before=relevant_signals,
            first_signal_lead_time=first_lead,
            last_signal_lead_time=last_lead,
            num_signals=len(relevant_signals),
            signal_types=[s.signal_type for s in relevant_signals],
        ))

    return analyses


# ---------------------------------------------------------------------------
# False positive analysis: signals that did NOT lead to goals
# ---------------------------------------------------------------------------
def count_false_positives(
    signals: list[DangerSignal],
    goals: list[Goal],
    window_seconds: float = 30.0,
) -> dict:
    """
    Count how many danger signals were NOT followed by a goal within the window.
    This gives us the false positive rate — critical for strategy viability.
    """
    total_signals = len(signals)
    true_positives = 0

    for signal in signals:
        # Check if any goal by the same team happens within window_seconds
        for goal in goals:
            if (goal.team == signal.team
                    and 0 < (goal.match_seconds - signal.match_seconds) <= window_seconds):
                true_positives += 1
                break

    false_positives = total_signals - true_positives

    return {
        "total_signals": total_signals,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision": true_positives / total_signals if total_signals > 0 else 0,
        "false_positive_rate": false_positives / total_signals if total_signals > 0 else 0,
    }


# ---------------------------------------------------------------------------
# Multi-match batch processing
# ---------------------------------------------------------------------------
def process_match(match_id: int) -> dict:
    """
    Process a single match: extract signals, goals, and analyze timing.
    Returns a dict with all analysis results.
    """
    try:
        events = sb.events(match_id=match_id)
    except Exception as e:
        return {"match_id": match_id, "error": str(e)}

    signals = extract_danger_signals(events)
    goals = extract_goals(events)

    # Analyze with different windows
    analyses_30s = analyze_goals(goals, signals, window_seconds=30.0, min_lead_time=0.5)
    analyses_15s = analyze_goals(goals, signals, window_seconds=15.0, min_lead_time=0.5)
    analyses_10s = analyze_goals(goals, signals, window_seconds=10.0, min_lead_time=0.5)
    analyses_5s = analyze_goals(goals, signals, window_seconds=5.0, min_lead_time=0.5)

    # False positive analysis
    fp_30s = count_false_positives(signals, goals, window_seconds=30.0)
    fp_15s = count_false_positives(signals, goals, window_seconds=15.0)
    fp_10s = count_false_positives(signals, goals, window_seconds=10.0)
    fp_5s = count_false_positives(signals, goals, window_seconds=5.0)

    # Get team names
    home_team = events["team"].unique()[0] if len(events) > 0 else "Unknown"
    away_team = events["team"].unique()[1] if len(events["team"].unique()) > 1 else "Unknown"

    return {
        "match_id": match_id,
        "home_team": home_team,
        "away_team": away_team,
        "total_events": len(events),
        "total_signals": len(signals),
        "total_goals": len(goals),
        "signals_per_type": pd.Series([s.signal_type for s in signals]).value_counts().to_dict(),
        "goals": goals,
        "analyses_30s": analyses_30s,
        "analyses_15s": analyses_15s,
        "analyses_10s": analyses_10s,
        "analyses_5s": analyses_5s,
        "false_positives_30s": fp_30s,
        "false_positives_15s": fp_15s,
        "false_positives_10s": fp_10s,
        "false_positives_5s": fp_5s,
    }


def process_competition(
    competition_id: int,
    season_id: int,
    max_matches: int = None,
) -> list[dict]:
    """Process all matches in a competition/season."""
    matches = sb.matches(competition_id=competition_id, season_id=season_id)

    if max_matches:
        matches = matches.head(max_matches)

    results = []
    for i, (_, match) in enumerate(matches.iterrows()):
        match_id = match["match_id"]
        home = match["home_team"]
        away = match["away_team"]
        score = f'{match.get("home_score", "?")} - {match.get("away_score", "?")}'

        print(f"  [{i+1}/{len(matches)}] {home} {score} {away} (id={match_id})...", end=" ", flush=True)

        result = process_match(match_id)
        if "error" not in result:
            print(f"signals={result['total_signals']}, goals={result['total_goals']}")
        else:
            print(f"ERROR: {result['error']}")

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(all_results: list[dict]) -> str:
    """Generate a comprehensive backtest report from processed matches."""

    # Filter out errors
    results = [r for r in all_results if "error" not in r]

    total_matches = len(results)
    total_goals = sum(r["total_goals"] for r in results)
    total_signals = sum(r["total_signals"] for r in results)

    # Aggregate signal type counts
    signal_types = {}
    for r in results:
        for sig_type, count in r["signals_per_type"].items():
            signal_types[sig_type] = signal_types.get(sig_type, 0) + count

    # Aggregate goal analysis across all windows
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("  ALGOBALL BACKTEST REPORT")
    report_lines.append("  StatsBomb Open Data Analysis")
    report_lines.append("=" * 80)
    report_lines.append(f"\n  Matches analyzed:     {total_matches}")
    report_lines.append(f"  Total goals:          {total_goals}")
    report_lines.append(f"  Total danger signals: {total_signals}")
    report_lines.append(f"  Signals per match:    {total_signals / total_matches:.1f}")
    report_lines.append(f"  Goals per match:      {total_goals / total_matches:.1f}")

    report_lines.append(f"\n  Signal type breakdown:")
    for sig_type, count in sorted(signal_types.items(), key=lambda x: -x[1]):
        report_lines.append(f"    {sig_type:20s}: {count:5d} ({count/total_signals*100:.1f}%)")

    # Per-window analysis
    for window_label, analysis_key, fp_key in [
        ("30 seconds", "analyses_30s", "false_positives_30s"),
        ("15 seconds", "analyses_15s", "false_positives_15s"),
        ("10 seconds", "analyses_10s", "false_positives_10s"),
        ("5 seconds",  "analyses_5s",  "false_positives_5s"),
    ]:
        report_lines.append(f"\n  {'─' * 70}")
        report_lines.append(f"  WINDOW: {window_label} before goal (min 0.5s lead time)")
        report_lines.append(f"  {'─' * 70}")

        all_analyses = []
        for r in results:
            all_analyses.extend(r[analysis_key])

        goals_with_signal = sum(1 for a in all_analyses if a.num_signals > 0)
        goals_without_signal = sum(1 for a in all_analyses if a.num_signals == 0)

        # Lead time stats (only for goals that had signals)
        lead_times = [a.first_signal_lead_time for a in all_analyses if a.num_signals > 0]
        last_lead_times = [a.last_signal_lead_time for a in all_analyses if a.num_signals > 0]

        # Aggregate false positives
        total_tp = sum(r[fp_key]["true_positives"] for r in results)
        total_fp = sum(r[fp_key]["false_positives"] for r in results)
        total_sig = total_tp + total_fp

        detection_rate = goals_with_signal / total_goals * 100 if total_goals > 0 else 0
        precision = total_tp / total_sig * 100 if total_sig > 0 else 0

        report_lines.append(f"    Goals with signal:    {goals_with_signal} / {total_goals} ({detection_rate:.1f}%)")
        report_lines.append(f"    Goals without signal: {goals_without_signal}")
        report_lines.append(f"    Signal precision:     {precision:.2f}% (signals that led to goals)")
        report_lines.append(f"    False positive rate:  {100 - precision:.2f}%")

        if lead_times:
            report_lines.append(f"\n    Lead time (first signal before goal):")
            report_lines.append(f"      Mean:   {np.mean(lead_times):.1f}s")
            report_lines.append(f"      Median: {np.median(lead_times):.1f}s")
            report_lines.append(f"      Min:    {np.min(lead_times):.1f}s")
            report_lines.append(f"      Max:    {np.max(lead_times):.1f}s")
            report_lines.append(f"      >3s:    {sum(1 for t in lead_times if t > 3)}/{len(lead_times)} "
                              f"({sum(1 for t in lead_times if t > 3)/len(lead_times)*100:.1f}%)")
            report_lines.append(f"      >5s:    {sum(1 for t in lead_times if t > 5)}/{len(lead_times)} "
                              f"({sum(1 for t in lead_times if t > 5)/len(lead_times)*100:.1f}%)")

        if last_lead_times:
            report_lines.append(f"\n    Lead time (last signal before goal):")
            report_lines.append(f"      Mean:   {np.mean(last_lead_times):.1f}s")
            report_lines.append(f"      Median: {np.median(last_lead_times):.1f}s")

    # Strategy viability assessment
    report_lines.append(f"\n{'=' * 80}")
    report_lines.append(f"  STRATEGY VIABILITY ASSESSMENT")
    report_lines.append(f"{'=' * 80}")

    # Use 10-second window as the most realistic
    analyses_10 = []
    for r in results:
        analyses_10.extend(r["analyses_10s"])

    goals_detected_10 = sum(1 for a in analyses_10 if a.num_signals > 0)
    lead_10 = [a.first_signal_lead_time for a in analyses_10 if a.num_signals > 0]
    leads_over_3 = sum(1 for t in lead_10 if t > 3) if lead_10 else 0

    agg_tp_10 = sum(r["false_positives_10s"]["true_positives"] for r in results)
    agg_fp_10 = sum(r["false_positives_10s"]["false_positives"] for r in results)
    precision_10 = agg_tp_10 / (agg_tp_10 + agg_fp_10) * 100 if (agg_tp_10 + agg_fp_10) > 0 else 0

    report_lines.append(f"\n  Using 10-second pre-goal window:")
    report_lines.append(f"    Detection rate:       {goals_detected_10}/{total_goals} goals detected "
                       f"({goals_detected_10/total_goals*100:.1f}%)")
    report_lines.append(f"    Signals with >3s lead: {leads_over_3}/{len(lead_10)} "
                       f"({leads_over_3/len(lead_10)*100:.1f}%)" if lead_10 else "    No signals detected")
    report_lines.append(f"    Signal precision:      {precision_10:.2f}%")
    report_lines.append(f"    Signals per goal:      {total_signals/total_goals:.1f}" if total_goals > 0 else "")

    report_lines.append(f"\n  Polymarket constraints:")
    report_lines.append(f"    Order delay:          ~3 seconds")
    report_lines.append(f"    Taker fee:            0.75%")
    report_lines.append(f"    Estimated slippage:   0.5-1.0%")
    report_lines.append(f"    Total cost per trade: ~1.25-1.75%")
    report_lines.append(f"\n  => To be profitable, the price jump after a goal must exceed ~1.75%")
    report_lines.append(f"     AND we need >3s of lead time on the signal.")

    report_lines.append(f"\n{'=' * 80}")

    return "\n".join(report_lines)


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("AlgoBall Backtest Engine")
    print("=" * 60)

    # Define competitions to analyze
    competitions = [
        ("UEFA Euro 2024", 55, 282),
        ("FIFA World Cup 2022", 43, 106),
        ("La Liga 2020/2021", 11, 90),
        ("La Liga 2019/2020", 11, 42),
    ]

    all_results = []

    for name, comp_id, season_id in competitions:
        print(f"\nProcessing: {name}")
        print("-" * 60)
        results = process_competition(comp_id, season_id)
        all_results.extend(results)

    # Generate and print report
    report = generate_report(all_results)
    print(report)

    # Save report to file
    with open("backtest_report.txt", "w") as f:
        f.write(report)
    print(f"\nReport saved to: backtest_report.txt")

    # Save raw data for further analysis
    summary_rows = []
    for r in all_results:
        if "error" in r:
            continue
        for window, key in [("30s", "analyses_30s"), ("15s", "analyses_15s"),
                            ("10s", "analyses_10s"), ("5s", "analyses_5s")]:
            for a in r[key]:
                summary_rows.append({
                    "match_id": r["match_id"],
                    "home_team": r["home_team"],
                    "away_team": r["away_team"],
                    "window": window,
                    "goal_minute": a.goal.minute,
                    "goal_second": a.goal.second,
                    "goal_team": a.goal.team,
                    "goal_player": a.goal.player,
                    "goal_xg": a.goal.xg,
                    "goal_type": a.goal.shot_type,
                    "num_signals": a.num_signals,
                    "first_lead_time_s": a.first_signal_lead_time,
                    "last_lead_time_s": a.last_signal_lead_time,
                    "signal_types": ",".join(a.signal_types),
                })

    df = pd.DataFrame(summary_rows)
    df.to_csv("backtest_goal_analysis.csv", index=False)
    print(f"Goal analysis saved to: backtest_goal_analysis.csv")
