"""
AlgoBall Bot — Score-Aware Strategy Engine (v2 — Codex issues fixed)
======================================================================
Given the current score and who just scored, determine which
Polymarket market to buy for maximum profit.

Fixes from Codex review:
  - Only processes single-goal transitions (multi-goal jumps handled upstream)
  - Cutoff works correctly with stoppage time (parsed upstream)
  - Validates score transition is exactly +1 goal

Core logic:
  - Equalizer (trailing team ties it): buy DRAW
  - Team takes or extends lead: buy that TEAM WIN
  - Trailing team pulls one back (still behind): buy DRAW
"""

import time
import logging
from dataclasses import dataclass
from typing import Optional

from bot.polymarket_client import MatchMarkets, ScoreUpdate

logger = logging.getLogger("algoball.strategy")


@dataclass
class TradeSignal:
    """A decision to buy a specific Polymarket market."""
    timestamp: float
    market_type: str          # "home_win", "draw", or "away_win"
    market_cid: str
    market_token: str
    reason: str
    score_before: str
    score_after: str
    scoring_side: str
    match_minute: int
    position_size: float


def select_market(
    score_update: ScoreUpdate,
    match_markets: MatchMarkets,
    position_size: float = 100.0,
    cutoff_minute: int = 88,
) -> Optional[TradeSignal]:
    """
    Given a single-goal score change, determine which market to buy.
    Returns None if we should skip (after cutoff, invalid transition, etc.)
    """
    # Check cutoff (stoppage time already parsed to real minutes upstream)
    if score_update.match_minute >= cutoff_minute:
        logger.info(f"SKIP: minute {score_update.match_minute} >= cutoff {cutoff_minute}")
        return None

    old_h = score_update.old_home_score
    old_a = score_update.old_away_score
    new_h = score_update.new_home_score
    new_a = score_update.new_away_score
    scorer = score_update.scoring_side

    # Validate: exactly one goal scored
    total_diff = (new_h - old_h) + (new_a - old_a)
    if total_diff != 1:
        logger.warning(f"SKIP: non-single-goal transition {old_h}-{old_a} → {new_h}-{new_a}")
        return None

    score_before = f"{old_h}-{old_a}"
    score_after = f"{new_h}-{new_a}"

    # Determine game state after the goal
    if new_h == new_a:
        # EQUALIZER — draw probability spikes
        market_type = "draw"
        market_info = match_markets.draw
        reason = f"Equalizer! {score_before} → {score_after}. Draw probability spiked."

    elif scorer == "home":
        if old_h <= old_a:
            # Home was trailing or tied, now takes the lead
            market_type = "home_win"
            market_info = match_markets.home_win
            if old_h == old_a:
                reason = f"Home breaks deadlock: {score_before} → {score_after}"
            else:
                # Home was behind, now tied — but we already handled tied above
                # This means home equalized — handled by new_h == new_a branch
                # So here old_h < old_a and new_h > old_h but new_h != new_a
                # → home pulled one back but still trails
                market_type = "draw"
                market_info = match_markets.draw
                reason = f"Home pulls back: {score_before} → {score_after}. Draw now closer."
        else:
            # Home was already leading, extends lead
            market_type = "home_win"
            market_info = match_markets.home_win
            reason = f"Home extends lead: {score_before} → {score_after}"

    elif scorer == "away":
        if old_a <= old_h:
            market_type = "away_win"
            market_info = match_markets.away_win
            if old_a == old_h:
                reason = f"Away breaks deadlock: {score_before} → {score_after}"
            else:
                market_type = "draw"
                market_info = match_markets.draw
                reason = f"Away pulls back: {score_before} → {score_after}. Draw now closer."
        else:
            market_type = "away_win"
            market_info = match_markets.away_win
            reason = f"Away extends lead: {score_before} → {score_after}"
    else:
        logger.warning(f"Unknown scorer: {scorer}")
        return None

    cid = market_info.get("cid", "")
    token = market_info.get("token", "")

    if not cid or not token:
        logger.error(f"No market info for {market_type}")
        return None

    signal = TradeSignal(
        timestamp=time.time(),
        market_type=market_type,
        market_cid=cid,
        market_token=token,
        reason=reason,
        score_before=score_before,
        score_after=score_after,
        scoring_side=scorer,
        match_minute=score_update.match_minute,
        position_size=position_size,
    )

    logger.info(f"TRADE SIGNAL: BUY {market_type.upper()} | {reason}")
    return signal


# ──────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────
def test_strategy():
    """Test the strategy engine with all common score transitions."""
    match = MatchMarkets(
        event_title="Test Match", home_team="Home FC", away_team="Away FC",
        home_win={"cid": "home_cid", "token": "home_token"},
        draw={"cid": "draw_cid", "token": "draw_token"},
        away_win={"cid": "away_cid", "token": "away_token"},
    )

    test_cases = [
        (0, 0, 1, 0, "home", "home_win", "Home breaks deadlock"),
        (0, 0, 0, 1, "away", "away_win", "Away breaks deadlock"),
        (1, 0, 2, 0, "home", "home_win", "Home extends lead"),
        (0, 1, 0, 2, "away", "away_win", "Away extends lead"),
        (1, 0, 1, 1, "away", "draw", "Away equalizes (1-1)"),
        (0, 1, 1, 1, "home", "draw", "Home equalizes (1-1)"),
        (2, 0, 2, 1, "away", "draw", "Away pulls back (2-1)"),
        (0, 2, 1, 2, "home", "draw", "Home pulls back (1-2)"),
        (2, 1, 2, 2, "away", "draw", "Away equalizes again (2-2)"),
        (1, 1, 2, 1, "home", "home_win", "Home takes lead from tie"),
        (1, 1, 1, 2, "away", "away_win", "Away takes lead from tie"),
        (3, 1, 4, 1, "home", "home_win", "Home extends big lead"),
        (3, 2, 3, 3, "away", "draw", "Away equalizes at 3-3"),
    ]

    print("\n  Score-Aware Strategy Test:")
    print(f"  {'Score Change':<15} {'Scorer':<8} {'Expected':<12} {'Got':<12} {'Reason':<45} {'Pass':>5}")
    print(f"  {'─' * 100}")

    all_pass = True
    for old_h, old_a, new_h, new_a, scorer, expected, description in test_cases:
        update = ScoreUpdate(
            timestamp=time.time(),
            old_home_score=old_h, old_away_score=old_a,
            new_home_score=new_h, new_away_score=new_a,
            scoring_side=scorer, match_minute=45,
        )
        signal = select_market(update, match, position_size=100, cutoff_minute=88)
        got = signal.market_type if signal else "NONE"
        passed = got == expected
        if not passed:
            all_pass = False
        print(f"  {old_h}-{old_a} → {new_h}-{new_a}      {scorer:<8} {expected:<12} {got:<12} "
              f"{description:<45} {'OK' if passed else 'FAIL':>5}")

    # Cutoff test
    update_late = ScoreUpdate(
        timestamp=time.time(),
        old_home_score=0, old_away_score=0,
        new_home_score=1, new_away_score=0,
        scoring_side="home", match_minute=89,
    )
    signal_late = select_market(update_late, match, cutoff_minute=88)
    cutoff_pass = signal_late is None
    print(f"  {'min 89 goal':<15} {'home':<8} {'SKIP':<12} {'SKIP' if cutoff_pass else 'TRADE':<12} "
          f"{'Should skip after minute 88':<45} {'OK' if cutoff_pass else 'FAIL':>5}")

    # Stoppage time test (92 = 90+2, should be skipped with cutoff 88)
    update_stoppage = ScoreUpdate(
        timestamp=time.time(),
        old_home_score=1, old_away_score=1,
        new_home_score=2, new_away_score=1,
        scoring_side="home", match_minute=92,  # Already parsed as 90+2=92 upstream
    )
    signal_stoppage = select_market(update_stoppage, match, cutoff_minute=88)
    stoppage_pass = signal_stoppage is None
    print(f"  {'min 90+2 goal':<15} {'home':<8} {'SKIP':<12} {'SKIP' if stoppage_pass else 'TRADE':<12} "
          f"{'Stoppage time goal skipped':<45} {'OK' if stoppage_pass else 'FAIL':>5}")

    # Multi-goal jump test (should be skipped)
    update_multi = ScoreUpdate(
        timestamp=time.time(),
        old_home_score=0, old_away_score=0,
        new_home_score=2, new_away_score=1,
        scoring_side="home", match_minute=60,
    )
    signal_multi = select_market(update_multi, match, cutoff_minute=88)
    multi_pass = signal_multi is None
    print(f"  {'0-0 → 2-1':<15} {'home':<8} {'SKIP':<12} {'SKIP' if multi_pass else 'TRADE':<12} "
          f"{'Multi-goal jump rejected':<45} {'OK' if multi_pass else 'FAIL':>5}")

    all_ok = all_pass and cutoff_pass and stoppage_pass and multi_pass
    print(f"\n  All tests passed: {all_ok}")
    return all_ok


if __name__ == "__main__":
    test_strategy()
