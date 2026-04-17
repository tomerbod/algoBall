"""
AlgoBall Bot — Polymarket Client (v2 — all Codex issues fixed)
================================================================
Responsibilities:
  1. Discover match markets (home/draw/away) via Gamma API
  2. Listen to Sports WebSocket for live score changes
  3. Place taker orders via CLOB API

Fixes from Codex review:
  - Seed initial score from first WS message (no false goal on connect)
  - Map markets by parsing team names from question text (not by position)
  - Parse stoppage time ("90+4:33")
  - Handle VAR score decreases (fire on_var_reversal callback)
  - Skip multi-goal jumps from reconnect gaps (0-0→2-1)
  - Rebuild WebSocket on reconnect with fresh object
  - Add raise_for_status on HTTP calls
"""

import json
import re
import time
import logging
import threading
import requests
from typing import Callable, Optional
from dataclasses import dataclass, field

import websocket

from bot.config import PolymarketConfig

logger = logging.getLogger("algoball.polymarket")


# ──────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────
@dataclass
class MatchMarkets:
    """The 3 Polymarket markets for a single football match."""
    event_title: str
    home_team: str
    away_team: str
    slug: str = ""

    home_win: dict = field(default_factory=dict)
    draw: dict = field(default_factory=dict)
    away_win: dict = field(default_factory=dict)

    home_score: int = 0
    away_score: int = 0
    match_minute: int = 0
    match_status: str = "pre_match"


@dataclass
class ScoreUpdate:
    """A single-goal score change detected from the WebSocket."""
    timestamp: float
    old_home_score: int
    old_away_score: int
    new_home_score: int
    new_away_score: int
    scoring_side: str       # "home" or "away"
    match_minute: int


# ──────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────
def parse_elapsed(elapsed: str) -> int:
    """
    Parse match elapsed time into minutes.
    Handles: "67:30", "45+2:10", "90+4:33", "HT", "FT", "".
    """
    if not elapsed:
        return 0
    elapsed = elapsed.strip()

    # "45+2:10" → base=45, added=2
    m = re.match(r"^(\d+)\+(\d+)", elapsed)
    if m:
        return int(m.group(1)) + int(m.group(2))

    # "67:30" → 67
    m = re.match(r"^(\d+)", elapsed)
    if m:
        return int(m.group(1))

    return 0


def _extract_team_from_question(question: str) -> Optional[str]:
    """
    Extract the team name from a Polymarket market question.
    E.g. "Will FC Bayern München win on 2026-04-15?" → "FC Bayern München"
    E.g. "Will Liverpool FC win on 2026-01-31?" → "Liverpool FC"
    """
    # Pattern: "Will <TEAM> win on <DATE>?"
    m = re.match(r"^Will (.+?) win\b", question, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Pattern: "Will <TEAM> vs. <TEAM> end in a draw?"
    # → this is the draw market, return None
    if "draw" in question.lower() or "end in a" in question.lower():
        return None

    return None


# ──────────────────────────────────────────────────────
# Polymarket Client
# ──────────────────────────────────────────────────────
class PolymarketClient:
    def __init__(self, config: PolymarketConfig):
        self.config = config
        self.current_match: Optional[MatchMarkets] = None  # Legacy single-match
        # Multi-match support: list of (match, on_score_change, on_var_reversal, score_initialized_flag)
        self._tracked_matches: list[dict] = []
        self.on_score_change: Optional[Callable[[ScoreUpdate], None]] = None
        self.on_var_reversal: Optional[Callable[[], None]] = None
        self._ws: Optional[websocket.WebSocketApp] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._running = False
        self._score_initialized = False  # Legacy single-match flag

    def register_match(
        self,
        match: MatchMarkets,
        on_score_change: Callable[[ScoreUpdate], None],
        on_var_reversal: Optional[Callable[[], None]] = None,
    ):
        """Register a match to monitor. Supports multiple simultaneous matches."""
        self._tracked_matches.append({
            "match": match,
            "on_score_change": on_score_change,
            "on_var_reversal": on_var_reversal,
            "score_initialized": False,
        })
        logger.info(f"Registered match for monitoring: {match.event_title}")

    # ──────────────────────────────────────────────────
    # Market discovery — fixed: map by team name, not position
    # ──────────────────────────────────────────────────
    def find_match_markets(self, team_a: str, team_b: str) -> Optional[MatchMarkets]:
        """Find all 3 markets (home/draw/away) for a match, mapping by team name."""
        logger.info(f"Searching for Polymarket markets: {team_a} vs {team_b}")

        for tag_id in [100977, 82, 1494, 100100, 101787, 102763, 102562, 102563, 102561, 102648]:
            try:
                # Prefer recent events, not highest volume (avoids matching old legs)
                resp = requests.get(f"{self.config.gamma_api}/events", params={
                    "tag_id": tag_id, "limit": 50,
                    "active": True, "closed": False,
                    "order": "start_date", "ascending": "false",
                }, timeout=15)
                resp.raise_for_status()
                events = resp.json()
            except requests.RequestException as e:
                logger.error(f"Gamma API error: {e}")
                continue

            for event in events:
                title = event.get("title", "")
                if not (team_a.lower()[:5] in title.lower() and
                        team_b.lower()[:5] in title.lower()):
                    continue

                # Skip events where all markets are closed
                markets = event.get("markets", [])
                if all(m.get("closed", True) for m in markets):
                    continue
                if len(markets) < 3:
                    continue

                slug = event.get("slug", "")
                match = MatchMarkets(
                    event_title=title,
                    home_team=team_a,
                    away_team=team_b,
                    slug=slug,
                )

                # Classify each market by parsing the question text
                draw_market = None
                team_markets = []  # (team_name_from_question, market_info)

                for m in markets:
                    q = m.get("question", "")
                    cid = m.get("conditionId", "")
                    tokens = json.loads(m.get("clobTokenIds", "[]"))
                    token_yes = tokens[0] if tokens else ""

                    market_info = {
                        "cid": cid,
                        "token": token_yes,
                        "question": q,
                    }

                    # Check if it's the draw market
                    if "draw" in q.lower() or "end in a" in q.lower():
                        draw_market = market_info
                        continue

                    # Extract team name from question
                    team_in_q = _extract_team_from_question(q)
                    if team_in_q:
                        team_markets.append((team_in_q, market_info))

                if not draw_market or len(team_markets) < 2:
                    continue

                match.draw = draw_market

                # Match team names to home/away
                # team_a = user-provided "home" name, team_b = "away"
                for team_name, minfo in team_markets:
                    tn_lower = team_name.lower()
                    if team_a.lower()[:5] in tn_lower or tn_lower[:5] in team_a.lower():
                        match.home_win = minfo
                    elif team_b.lower()[:5] in tn_lower or tn_lower[:5] in team_b.lower():
                        match.away_win = minfo

                # If fuzzy matching failed, fall back but warn
                if not match.home_win or not match.away_win:
                    remaining = [m for _, m in team_markets
                                 if m != match.home_win and m != match.away_win]
                    if not match.home_win and remaining:
                        match.home_win = remaining.pop(0)
                        logger.warning(f"Could not match home team by name, using: {match.home_win.get('question', '')[:50]}")
                    if not match.away_win and remaining:
                        match.away_win = remaining.pop(0)
                        logger.warning(f"Could not match away team by name, using: {match.away_win.get('question', '')[:50]}")

                if match.home_win and match.draw and match.away_win:
                    self.current_match = match
                    logger.info(f"Found match: {title}")
                    logger.info(f"  Slug: {slug}")
                    logger.info(f"  Home: {match.home_win.get('question', '')[:60]}")
                    logger.info(f"  Draw: {match.draw.get('question', '')[:60]}")
                    logger.info(f"  Away: {match.away_win.get('question', '')[:60]}")
                    return match

        logger.warning(f"No match found for {team_a} vs {team_b}")
        return None

    # ──────────────────────────────────────────────────
    # Sports WebSocket — fixed: reconnect with fresh object
    # ──────────────────────────────────────────────────
    def start_websocket(self):
        """Connect to the Polymarket Sports WebSocket (push-based)."""
        self._running = True
        self._score_initialized = False
        self._ws_thread = threading.Thread(target=self._ws_connect_loop, daemon=True)
        self._ws_thread.start()

    def _ws_connect_loop(self):
        """Reconnect loop — builds a fresh WebSocketApp on each attempt."""
        while self._running:
            logger.info("Connecting to Polymarket Sports WebSocket...")
            try:
                ws = websocket.WebSocketApp(
                    self.config.sports_ws,
                    on_message=self._on_ws_message,
                    on_error=self._on_ws_error,
                    on_close=self._on_ws_close,
                    on_open=self._on_ws_open,
                )
                self._ws = ws
                ws.run_forever(ping_interval=0)  # We handle ping/pong manually
            except Exception as e:
                logger.error(f"WebSocket connection failed: {e}")

            if self._running:
                logger.info("Reconnecting in 3 seconds...")
                time.sleep(3)
                self._score_initialized = False  # Re-seed on reconnect

    def _on_ws_open(self, ws):
        logger.info("Sports WebSocket connected — listening for score updates")

    def _on_ws_error(self, ws, error):
        logger.error(f"WebSocket error: {error}")

    def _on_ws_close(self, ws, close_status, close_msg):
        logger.info(f"WebSocket closed: {close_status} {close_msg}")

    def _on_ws_message(self, ws, message):
        # Handle ping/pong keepalive
        if message == "ping":
            ws.send("pong")
            return

        try:
            data = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return

        try:
            self._handle_ws_message(data)
        except Exception as e:
            import traceback
            logger.error(
                f"EXCEPTION in _handle_ws_message: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}"
            )

    def _handle_ws_message(self, data: dict):
        """
        Process a Sports WebSocket message.
        Routes to legacy single-match (self.current_match) AND all tracked matches.
        """
        # Legacy single-match path (backwards compat)
        if self.current_match and self._message_matches(data, self.current_match):
            self._process_score_for_match(
                data=data,
                match=self.current_match,
                score_initialized_getter=lambda: self._score_initialized,
                score_initialized_setter=lambda v: setattr(self, "_score_initialized", v),
                on_score_change=self.on_score_change,
                on_var_reversal=self.on_var_reversal,
            )

        # Multi-match path: route to each registered match
        for entry in self._tracked_matches:
            match = entry["match"]
            if self._message_matches(data, match):
                self._process_score_for_match(
                    data=data,
                    match=match,
                    score_initialized_getter=lambda e=entry: e["score_initialized"],
                    score_initialized_setter=lambda v, e=entry: e.__setitem__("score_initialized", v),
                    on_score_change=entry["on_score_change"],
                    on_var_reversal=entry["on_var_reversal"],
                )

    def _process_score_for_match(
        self,
        data: dict,
        match: MatchMarkets,
        score_initialized_getter: Callable[[], bool],
        score_initialized_setter: Callable[[bool], None],
        on_score_change: Optional[Callable[[ScoreUpdate], None]],
        on_var_reversal: Optional[Callable[[], None]],
    ):
        """Process a single WS message for one specific match."""
        # Parse score
        score_str = data.get("score", "")
        if not score_str or "-" not in score_str:
            return

        try:
            parts = score_str.split("-")
            new_home = int(parts[0].strip())
            new_away = int(parts[1].strip())
        except (ValueError, IndexError):
            return

        # Parse match minute (handles stoppage time)
        match_minute = parse_elapsed(data.get("elapsed", ""))

        # Update match status
        if data.get("ended"):
            match.match_status = "ended"
        elif data.get("live"):
            match.match_status = "live"
        match.match_minute = match_minute

        # FIRST MESSAGE: seed the score, don't trade
        if not score_initialized_getter():
            match.home_score = new_home
            match.away_score = new_away
            score_initialized_setter(True)
            logger.info(
                f"[{match.event_title[:30]}] Score seeded: {new_home}-{new_away} "
                f"(min {match_minute}, status={match.match_status})"
            )
            return

        # Check for score change
        old_home = match.home_score
        old_away = match.away_score

        if new_home == old_home and new_away == old_away:
            return  # No change

        # SCORE DECREASED — VAR disallowed goal
        if new_home < old_home or new_away < old_away:
            logger.warning(
                f"[{match.event_title[:30]}] VAR REVERSAL: "
                f"{old_home}-{old_away} → {new_home}-{new_away}"
            )
            match.home_score = new_home
            match.away_score = new_away
            if on_var_reversal:
                on_var_reversal()
            return

        # MULTI-GOAL JUMP — reconnect gap, skip
        home_diff = new_home - old_home
        away_diff = new_away - old_away
        total_goals = home_diff + away_diff

        if total_goals > 1:
            logger.warning(
                f"[{match.event_title[:30]}] Multi-goal jump: "
                f"{old_home}-{old_away} → {new_home}-{new_away} "
                f"({total_goals} goals) — skipping trade, updating score"
            )
            match.home_score = new_home
            match.away_score = new_away
            return

        # SINGLE GOAL
        now = time.time()

        if home_diff == 1:
            scoring_side = "home"
        elif away_diff == 1:
            scoring_side = "away"
        else:
            logger.warning(f"[{match.event_title[:30]}] Unexpected score change")
            match.home_score = new_home
            match.away_score = new_away
            return

        # Update stored score
        match.home_score = new_home
        match.away_score = new_away

        logger.warning(
            f"⚡ GOAL! [{match.event_title[:30]}] "
            f"{old_home}-{old_away} → {new_home}-{new_away} "
            f"({scoring_side} scored, min {match_minute})"
        )

        update = ScoreUpdate(
            timestamp=now,
            old_home_score=old_home,
            old_away_score=old_away,
            new_home_score=new_home,
            new_away_score=new_away,
            scoring_side=scoring_side,
            match_minute=match_minute,
        )

        if on_score_change:
            try:
                on_score_change(update)
            except Exception as e:
                import traceback
                logger.error(
                    f"EXCEPTION in on_score_change callback: {type(e).__name__}: {e}\n"
                    f"{traceback.format_exc()}"
                )

    def _message_matches(self, data: dict, match: MatchMarkets) -> bool:
        """Check if a WS message belongs to a specific match."""
        if not match:
            return False

        msg_slug = data.get("slug", "")
        match_slug = match.slug

        # Match by slug
        if match_slug and msg_slug:
            if match_slug in msg_slug or msg_slug in match_slug:
                return True

        # Fallback: match by team abbreviations
        home_abbr = data.get("homeTeam", "").lower()
        away_abbr = data.get("awayTeam", "").lower()
        our_home = match.home_team.lower()[:4]
        our_away = match.away_team.lower()[:4]

        return (
            (our_home in home_abbr or home_abbr in our_home) and
            (our_away in away_abbr or away_abbr in our_away)
        )

    def _is_our_match(self, data: dict) -> bool:
        """Legacy method for backwards compatibility."""
        return self._message_matches(data, self.current_match)

    # ──────────────────────────────────────────────────
    # CLOB API — fixed: raise_for_status on HTTP calls
    # ──────────────────────────────────────────────────
    def get_market_price(self, token_id: str, side: str = "buy") -> Optional[float]:
        """Get the current best price for a token."""
        try:
            resp = requests.get(
                f"{self.config.clob_api}/price",
                params={"token_id": token_id, "side": side},
                timeout=5,
            )
            resp.raise_for_status()
            data = resp.json()
            price = data.get("price")
            if price is not None:
                return float(price)
            return None
        except requests.RequestException as e:
            logger.debug(f"Price fetch error: {e}")
            return None

    def get_order_book(self, token_id: str) -> dict:
        """Get the full order book for a token."""
        try:
            resp = requests.get(
                f"{self.config.clob_api}/book",
                params={"token_id": token_id},
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            logger.error(f"Order book error: {e}")
            return {}

    def place_taker_buy(self, token_id: str, amount: float, dry_run: bool = True) -> dict:
        """Place a taker buy. Only simulates in dry_run. Refuses in live mode until implemented."""
        price = self.get_market_price(token_id, "buy")
        if not price or price <= 0:
            return {"error": "Could not get valid price"}

        shares = amount / price

        if dry_run:
            logger.info(f"[DRY RUN] TAKER BUY: ${amount:.0f} at ${price:.4f} = {shares:.0f} shares")
            return {
                "status": "DRY_RUN", "price": price,
                "amount": amount, "shares": shares, "timestamp": time.time(),
            }

        # LIVE MODE — not implemented, refuse cleanly
        logger.error("LIVE ORDER REJECTED: order execution not implemented. Install py-clob-client.")
        return {"error": "Live trading not implemented", "price": price, "shares": shares}

    def place_taker_sell(self, token_id: str, shares: float, dry_run: bool = True) -> dict:
        """Place a taker sell. Only simulates in dry_run."""
        price = self.get_market_price(token_id, "sell")
        if not price or price <= 0:
            return {"error": "Could not get valid price"}

        amount = shares * price

        if dry_run:
            logger.info(f"[DRY RUN] TAKER SELL: {shares:.0f} shares at ${price:.4f} = ${amount:.0f}")
            return {
                "status": "DRY_RUN", "price": price,
                "shares": shares, "amount": amount, "timestamp": time.time(),
            }

        logger.error("LIVE ORDER REJECTED: order execution not implemented.")
        return {"error": "Live trading not implemented", "price": price, "shares": shares}

    def stop(self):
        """Stop the WebSocket connection."""
        self._running = False
        if self._ws:
            self._ws.close()
        logger.info("Polymarket client stopped")
