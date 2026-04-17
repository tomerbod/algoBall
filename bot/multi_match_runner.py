"""
AlgoBall — Multi-Match Runner
==============================
Monitor multiple live football matches simultaneously with a single WebSocket.
Uses the register_match() API on PolymarketClient (no monkey-patching).

Usage:
  python -m bot.multi_match_runner \\
    --matches "Aston Villa:Bologna" "Celta:Freiburg" "Betis:Braga" \\
    --size 100 --duration 1800
"""

import time
import json
import logging
import argparse
import threading
from datetime import datetime, timezone
from pathlib import Path

from bot.config import Config, setup_logging
from bot.polymarket_client import PolymarketClient, MatchMarkets, ScoreUpdate
from bot.strategy import select_market
from bot.goal_chaser import GoalChaserBot

logger = logging.getLogger("algoball.multi")


class MatchMonitor:
    """
    Monitors a single match. Owned by the multi-match runner.
    Handles trade execution via its own GoalChaserBot-like logic.
    """

    def __init__(self, match: MatchMarkets, polymarket: PolymarketClient, config: Config):
        self.match = match
        self.polymarket = polymarket
        self.config = config
        self.trade_log: list[dict] = []
        self._positions: list[dict] = []
        self._lock = threading.Lock()
        self.label = f"[{match.home_team} vs {match.away_team}]"

    def on_score_change(self, update: ScoreUpdate):
        """Called from WebSocket thread when a single goal is detected."""
        now = time.time()
        ts_str = datetime.fromtimestamp(now, timezone.utc).strftime('%H:%M:%S.%f')[:-3]

        # Snapshot prices at detection
        prices_at_detection = {}
        for mtype in ["home_win", "draw", "away_win"]:
            market = getattr(self.match, mtype)
            token = market.get("token", "")
            if token:
                prices_at_detection[mtype] = self.polymarket.get_market_price(token, "buy")

        logger.warning(
            f"⚡ GOAL {self.label} at {ts_str} UTC | "
            f"{update.old_home_score}-{update.old_away_score} → "
            f"{update.new_home_score}-{update.new_away_score} | "
            f"{update.scoring_side} scored | min {update.match_minute}"
        )
        logger.info(
            f"  Prices at detection: "
            f"Home={prices_at_detection.get('home_win')}, "
            f"Draw={prices_at_detection.get('draw')}, "
            f"Away={prices_at_detection.get('away_win')}"
        )

        self.trade_log.append({
            "action": "GOAL_DETECTED",
            "match": self.match.event_title,
            "detection_timestamp": now,
            "detection_utc": ts_str,
            "old_score": f"{update.old_home_score}-{update.old_away_score}",
            "new_score": f"{update.new_home_score}-{update.new_away_score}",
            "scoring_side": update.scoring_side,
            "match_minute": update.match_minute,
            "prices_at_detection": prices_at_detection,
        })

        signal = select_market(
            update, self.match,
            position_size=self.config.strategy.position_size,
            cutoff_minute=self.config.strategy.cutoff_minute,
        )

        if signal:
            self._execute_trade(signal)

    def on_var_reversal(self):
        logger.warning(f"VAR REVERSAL {self.label} — closing all positions")
        with self._lock:
            positions_to_close = list(self._positions)
            self._positions.clear()
        for pos in positions_to_close:
            self._close_position(pos, "var_reversal")

    def _execute_trade(self, signal):
        now = time.time()
        dry_run = self.config.strategy.dry_run

        logger.info(f"{self.label} TRADE: BUY {signal.market_type.upper()} | {signal.reason}")

        price = self.polymarket.get_market_price(signal.market_token, "buy")
        if not price:
            return

        buy_result = self.polymarket.place_taker_buy(
            token_id=signal.market_token,
            amount=signal.position_size,
            dry_run=dry_run,
        )

        if "error" in buy_result and not dry_run:
            return

        entry_price = buy_result.get("price", price)
        shares = buy_result.get("shares", signal.position_size / entry_price)

        self.trade_log.append({
            "action": "BUY",
            "match": self.match.event_title,
            "timestamp": now,
            "market_type": signal.market_type,
            "reason": signal.reason,
            "price": entry_price,
            "shares": shares,
            "amount": signal.position_size,
        })

        position = {
            "token_id": signal.market_token,
            "market_type": signal.market_type,
            "entry_price": entry_price,
            "shares": shares,
            "entry_time": now,
        }
        with self._lock:
            self._positions.append(position)

        logger.info(f"  {self.label} Bought {shares:.0f} @ ${entry_price:.4f} — will sell in 30s")

    def _close_position(self, position, exit_reason="hold_30s"):
        now = time.time()
        dry_run = self.config.strategy.dry_run
        token_id = position["token_id"]
        shares = position["shares"]
        entry_price = position["entry_price"]
        hold_time = now - position["entry_time"]

        prices_at_exit = {}
        for mtype in ["home_win", "draw", "away_win"]:
            market = getattr(self.match, mtype)
            token = market.get("token", "")
            if token:
                prices_at_exit[mtype] = self.polymarket.get_market_price(token, "sell")

        exit_price = self.polymarket.get_market_price(token_id, "sell") or entry_price

        self.polymarket.place_taker_sell(
            token_id=token_id, shares=shares, dry_run=dry_run,
        )

        pnl = shares * (exit_price - entry_price)
        fee = (shares * entry_price * 0.0075) + (shares * exit_price * 0.0075)
        net_pnl = pnl - fee

        logger.info(
            f"{self.label} EXIT ({exit_reason}): "
            f"${entry_price:.4f} → ${exit_price:.4f} | "
            f"Net ${net_pnl:+.2f} | Hold {hold_time:.1f}s"
        )

        self.trade_log.append({
            "action": "SELL",
            "match": self.match.event_title,
            "timestamp": now,
            "exit_reason": exit_reason,
            "market_type": position["market_type"],
            "price": exit_price,
            "shares": shares,
            "pnl_gross": pnl,
            "pnl_net": net_pnl,
            "hold_seconds": hold_time,
            "prices_at_exit": prices_at_exit,
        })

    def check_exits(self):
        """Check all positions for 30s hold expiry."""
        now = time.time()
        to_close = []
        with self._lock:
            remaining = []
            for pos in self._positions:
                if now - pos["entry_time"] >= 30:
                    to_close.append(pos)
                else:
                    remaining.append(pos)
            self._positions = remaining

        for pos in to_close:
            self._close_position(pos, "hold_30s")

    def close_all(self):
        with self._lock:
            remaining = list(self._positions)
            self._positions.clear()
        for pos in remaining:
            self._close_position(pos, "shutdown")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", nargs="+", required=True,
                        help='List of "Home:Away" pairs')
    parser.add_argument("--size", type=float, default=100)
    parser.add_argument("--duration", type=int, default=1800,
                        help="Max run duration in seconds")
    parser.add_argument("--cutoff", type=int, default=88)
    args = parser.parse_args()

    config = Config()
    config.strategy.position_size = args.size
    config.strategy.cutoff_minute = args.cutoff
    config.strategy.dry_run = True

    root = logging.getLogger("algoball")
    if not root.handlers:
        setup_logging(config)

    logger.info("AlgoBall Multi-Match Runner")
    logger.info(f"Monitoring {len(args.matches)} matches for {args.duration}s")
    logger.info("")

    # Shared Polymarket client (single WebSocket connection)
    polymarket = PolymarketClient(config.polymarket)

    # Find all matches and register them
    monitors: list[MatchMonitor] = []
    for pair in args.matches:
        if ":" not in pair:
            logger.error(f"Invalid match format (use Home:Away): {pair}")
            continue
        home, away = pair.split(":", 1)
        match = polymarket.find_match_markets(home.strip(), away.strip())
        if not match:
            logger.warning(f"Match not found: {home} vs {away}")
            continue

        monitor = MatchMonitor(match, polymarket, config)
        polymarket.register_match(
            match,
            on_score_change=monitor.on_score_change,
            on_var_reversal=monitor.on_var_reversal,
        )
        monitors.append(monitor)

    if not monitors:
        logger.error("No matches registered — exiting")
        return

    logger.info(f"\n{len(monitors)} matches registered. Starting WebSocket...")
    polymarket.start_websocket()

    logger.info("Bots RUNNING. Press Ctrl+C to stop.\n")

    start = time.time()
    try:
        while time.time() - start < args.duration:
            for m in monitors:
                m.check_exits()
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    finally:
        for m in monitors:
            m.close_all()
        polymarket.stop()

        # Save combined logs
        all_trades = []
        for m in monitors:
            all_trades.extend(m.trade_log)

        if all_trades:
            log_dir = Path("bot/logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "multi_match_trades.json", "w") as f:
                json.dump(all_trades, f, indent=2, default=str)
            logger.info(f"Saved {len(all_trades)} events to bot/logs/multi_match_trades.json")

        # Summary
        goals = [t for t in all_trades if t.get("action") == "GOAL_DETECTED"]
        buys = [t for t in all_trades if t.get("action") == "BUY"]
        sells = [t for t in all_trades if t.get("action") == "SELL"]
        pnl = sum(t.get("pnl_net", 0) for t in sells)

        logger.info("")
        logger.info("=" * 60)
        logger.info("MULTI-MATCH SESSION SUMMARY")
        logger.info(f"  Matches monitored: {len(monitors)}")
        logger.info(f"  Goals detected:    {len(goals)}")
        logger.info(f"  Buys:              {len(buys)}")
        logger.info(f"  Sells:             {len(sells)}")
        logger.info(f"  Total P&L:         ${pnl:+.2f}")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
