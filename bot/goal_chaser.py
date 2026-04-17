"""
AlgoBall Bot — Goal Chaser Orchestrator (v2 — all Codex issues fixed)
=======================================================================
Polymarket-only goal chaser using the Sports WebSocket.

Fixes from Codex review:
  - Position list with threading lock (handles 2 goals in 30s)
  - VAR reversal: immediately close all positions
  - Live mode blocked until order execution is implemented
  - No duplicate log handlers
  - Clean separation of concerns

Flow:
  1. Sports WebSocket pushes score change → "team X scored"
  2. Strategy picks the best market → "buy DRAW"
  3. Place taker buy on CLOB → hold 30s → sell
"""

import time
import json
import logging
import argparse
import threading
from datetime import datetime, timezone
from pathlib import Path

from bot.config import Config, setup_logging
from bot.polymarket_client import PolymarketClient, ScoreUpdate, MatchMarkets
from bot.strategy import select_market, TradeSignal

logger = logging.getLogger("algoball.bot")


class GoalChaserBot:
    def __init__(self, config: Config):
        self.config = config
        self.polymarket = PolymarketClient(config.polymarket)

        self.match_markets: MatchMarkets | None = None
        self._positions: list[dict] = []        # All open positions
        self._positions_lock = threading.Lock()  # Thread safety
        self.trade_log: list[dict] = []
        self._running = False

    # ──────────────────────────────────────────────────
    # Setup
    # ──────────────────────────────────────────────────
    def setup(self, home_team: str, away_team: str) -> bool:
        """Find all 3 markets on Polymarket for the given match."""
        logger.info("=" * 60)
        logger.info("SETUP: Finding Polymarket markets...")

        self.match_markets = self.polymarket.find_match_markets(home_team, away_team)
        if not self.match_markets:
            logger.error("Could not find match on Polymarket")
            return False

        # Show current prices
        for mtype, label in [("home_win", "Home"), ("draw", "Draw"), ("away_win", "Away")]:
            market = getattr(self.match_markets, mtype)
            token = market.get("token", "")
            if token:
                price = self.polymarket.get_market_price(token, "buy")
                if price:
                    logger.info(f"  {label}: ${price:.4f} ({price*100:.1f}%)")
                else:
                    logger.info(f"  {label}: no price (market may be closed)")

        logger.info("")
        logger.info("SETUP COMPLETE")
        logger.info(f"  Match:    {self.match_markets.event_title}")
        logger.info(f"  Mode:     {'DRY RUN' if self.config.strategy.dry_run else 'LIVE'}")
        logger.info(f"  Size:     ${self.config.strategy.position_size:,.0f}")
        logger.info(f"  Cutoff:   minute {self.config.strategy.cutoff_minute}")
        logger.info(f"  Hold:     30 seconds per trade")
        logger.info(f"  Source:   Polymarket Sports WebSocket (push)")
        logger.info("=" * 60)
        return True

    # ──────────────────────────────────────────────────
    # Callbacks (called from WebSocket thread)
    # ──────────────────────────────────────────────────
    def _on_score_change(self, update: ScoreUpdate):
        """Called from WebSocket thread when a single goal is detected."""
        now = time.time()
        ts_str = datetime.fromtimestamp(now, timezone.utc).strftime('%H:%M:%S.%f')[:-3]

        # Immediately snapshot all 3 market prices at the moment of detection
        prices_at_detection = {}
        for mtype, attr in [("home_win", "home_win"), ("draw", "draw"), ("away_win", "away_win")]:
            market = getattr(self.match_markets, attr)
            token = market.get("token", "")
            if token:
                price = self.polymarket.get_market_price(token, "buy")
                prices_at_detection[mtype] = price

        logger.warning(
            f"⚡ GOAL DETECTED at {ts_str} UTC | "
            f"{update.old_home_score}-{update.old_away_score} → "
            f"{update.new_home_score}-{update.new_away_score} | "
            f"{update.scoring_side} scored | min {update.match_minute}"
        )
        logger.info(
            f"  Prices at detection: "
            f"Home={prices_at_detection.get('home_win', '?')}, "
            f"Draw={prices_at_detection.get('draw', '?')}, "
            f"Away={prices_at_detection.get('away_win', '?')}"
        )

        # Save goal event with full context for analysis
        goal_event = {
            "detection_timestamp": now,
            "detection_utc": ts_str,
            "old_score": f"{update.old_home_score}-{update.old_away_score}",
            "new_score": f"{update.new_home_score}-{update.new_away_score}",
            "scoring_side": update.scoring_side,
            "match_minute": update.match_minute,
            "prices_at_detection": prices_at_detection,
        }
        self.trade_log.append({"action": "GOAL_DETECTED", **goal_event})

        signal = select_market(
            update,
            self.match_markets,
            position_size=self.config.strategy.position_size,
            cutoff_minute=self.config.strategy.cutoff_minute,
        )

        if signal:
            self._execute_trade(signal)

    def _on_var_reversal(self):
        """Called when a goal is reversed by VAR — immediately close all positions."""
        logger.warning("VAR REVERSAL — closing all open positions immediately")
        with self._positions_lock:
            positions_to_close = list(self._positions)
            self._positions.clear()

        for pos in positions_to_close:
            self._close_position(pos, exit_reason="var_reversal")

    # ──────────────────────────────────────────────────
    # Trade execution (thread-safe)
    # ──────────────────────────────────────────────────
    def _execute_trade(self, signal: TradeSignal):
        """Execute a trade. Thread-safe — can be called from WS thread."""
        now = time.time()
        dry_run = self.config.strategy.dry_run

        logger.info("=" * 60)
        logger.info(f"{'[DRY RUN] ' if dry_run else ''}EXECUTING TRADE")
        logger.info(f"  Market: {signal.market_type.upper()}")
        logger.info(f"  Reason: {signal.reason}")
        logger.info(f"  Score:  {signal.score_before} → {signal.score_after}")
        logger.info(f"  Size:   ${signal.position_size:,.0f}")

        price = self.polymarket.get_market_price(signal.market_token, "buy")
        if not price:
            logger.error("Could not get price, skipping trade")
            return

        logger.info(f"  Price:  ${price:.4f} ({price*100:.1f}%)")

        buy_result = self.polymarket.place_taker_buy(
            token_id=signal.market_token,
            amount=signal.position_size,
            dry_run=dry_run,
        )

        if "error" in buy_result and not dry_run:
            logger.error(f"Order failed: {buy_result['error']} — no position opened")
            return

        entry_price = buy_result.get("price", price)
        shares = buy_result.get("shares", signal.position_size / entry_price)

        # Log the trade
        self.trade_log.append({
            "timestamp": now,
            "time_utc": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "action": "BUY",
            "market_type": signal.market_type,
            "reason": signal.reason,
            "score": signal.score_after,
            "price": entry_price,
            "shares": shares,
            "amount": signal.position_size,
            "dry_run": dry_run,
        })

        # Add to positions list (thread-safe)
        position = {
            "token_id": signal.market_token,
            "market_type": signal.market_type,
            "entry_price": entry_price,
            "shares": shares,
            "entry_time": now,
        }
        with self._positions_lock:
            self._positions.append(position)

        logger.info(f"  Bought {shares:.0f} shares at ${entry_price:.4f}")
        sell_time = datetime.fromtimestamp(now + 30, timezone.utc).strftime("%H:%M:%S")
        logger.info(f"  Will sell in 30s (at {sell_time} UTC)")
        logger.info(f"  Open positions: {len(self._positions)}")
        logger.info("=" * 60)

    def _close_position(self, position: dict, exit_reason: str = "hold_30s"):
        """Close a single position. Also snapshots all 3 prices at exit for analysis."""
        now = time.time()
        ts_str = datetime.fromtimestamp(now, timezone.utc).strftime('%H:%M:%S.%f')[:-3]
        dry_run = self.config.strategy.dry_run
        token_id = position["token_id"]
        shares = position["shares"]
        entry_price = position["entry_price"]
        hold_time = now - position["entry_time"]

        # Snapshot ALL 3 prices at exit time (for measuring price absorption)
        prices_at_exit = {}
        for mtype, attr in [("home_win", "home_win"), ("draw", "draw"), ("away_win", "away_win")]:
            market = getattr(self.match_markets, attr)
            token = market.get("token", "")
            if token:
                prices_at_exit[mtype] = self.polymarket.get_market_price(token, "sell")

        exit_price = self.polymarket.get_market_price(token_id, "sell")
        if not exit_price:
            exit_price = entry_price

        self.polymarket.place_taker_sell(
            token_id=token_id, shares=shares, dry_run=dry_run,
        )

        pnl = shares * (exit_price - entry_price)
        fee = (shares * entry_price * 0.0075) + (shares * exit_price * 0.0075)
        net_pnl = pnl - fee

        logger.info(
            f"{'[DRY RUN] ' if dry_run else ''}EXIT ({exit_reason}) at {ts_str}: "
            f"{position['market_type']} | "
            f"${entry_price:.4f} → ${exit_price:.4f} | "
            f"Gross ${pnl:+.2f} | Fee ${fee:.2f} | Net ${net_pnl:+.2f} | "
            f"Hold {hold_time:.1f}s"
        )
        logger.info(
            f"  Prices at exit: "
            f"Home={prices_at_exit.get('home_win', '?')}, "
            f"Draw={prices_at_exit.get('draw', '?')}, "
            f"Away={prices_at_exit.get('away_win', '?')}"
        )

        self.trade_log.append({
            "timestamp": now,
            "time_utc": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "action": "SELL",
            "market_type": position["market_type"],
            "exit_reason": exit_reason,
            "price": exit_price,
            "shares": shares,
            "pnl_gross": pnl,
            "pnl_net": net_pnl,
            "hold_seconds": hold_time,
            "prices_at_exit": prices_at_exit,
            "dry_run": dry_run,
        })

    def _check_exits(self):
        """Check all positions for 30s hold expiry. Thread-safe."""
        now = time.time()
        to_close = []

        with self._positions_lock:
            remaining = []
            for pos in self._positions:
                if now - pos["entry_time"] >= 30:
                    to_close.append(pos)
                else:
                    remaining.append(pos)
            self._positions = remaining

        for pos in to_close:
            self._close_position(pos, exit_reason="hold_30s")

    # ──────────────────────────────────────────────────
    # Main loop
    # ──────────────────────────────────────────────────
    def run(self):
        """Start the bot — connect WebSocket and wait for goals."""
        self._running = True

        # Wire callbacks
        self.polymarket.on_score_change = self._on_score_change
        self.polymarket.on_var_reversal = self._on_var_reversal

        # Start WebSocket
        self.polymarket.start_websocket()

        logger.info("Bot is RUNNING. Listening for goals via WebSocket...")
        logger.info("Press Ctrl+C to stop.\n")

        try:
            while self._running:
                self._check_exits()
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
        finally:
            self.stop()

    def stop(self):
        """Stop the bot, close positions, save logs."""
        self._running = False

        # Close any remaining positions
        with self._positions_lock:
            remaining = list(self._positions)
            self._positions.clear()
        for pos in remaining:
            self._close_position(pos, exit_reason="bot_shutdown")

        self.polymarket.stop()

        # Save trade log
        log_dir = Path("bot/logs")
        log_dir.mkdir(parents=True, exist_ok=True)

        if self.trade_log:
            trades_path = log_dir / "trades.json"
            with open(trades_path, "w") as f:
                json.dump(self.trade_log, f, indent=2, default=str)
            logger.info(f"Trade log saved: {trades_path} ({len(self.trade_log)} trades)")

        # Summary
        buys = [t for t in self.trade_log if t.get("action") == "BUY"]
        sells = [t for t in self.trade_log if t.get("action") == "SELL"]
        total_pnl = sum(t.get("pnl_net", 0) for t in sells)

        logger.info("")
        logger.info("=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info(f"  Buys:      {len(buys)}")
        logger.info(f"  Sells:     {len(sells)}")
        logger.info(f"  Total P&L: ${total_pnl:+.2f}")
        logger.info("=" * 60)


# ──────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AlgoBall Goal Chaser Bot")
    parser.add_argument("--home", required=True, help="Home team name")
    parser.add_argument("--away", required=True, help="Away team name")
    parser.add_argument("--mode", choices=["monitor", "dry_run", "live"], default="dry_run")
    parser.add_argument("--size", type=float, default=100, help="Position size in dollars")
    parser.add_argument("--cutoff", type=int, default=88, help="Stop trading after this minute")
    args = parser.parse_args()

    # Block live mode
    if args.mode == "live":
        print("ERROR: Live trading is not yet implemented.")
        print("Use --mode dry_run to simulate trades, or --mode monitor to watch.")
        print("Live mode requires py-clob-client integration (coming soon).")
        return

    config = Config()
    config.strategy.position_size = args.size
    config.strategy.cutoff_minute = args.cutoff
    config.strategy.dry_run = True  # Always dry_run until live is implemented

    # Prevent duplicate log handlers
    root_logger = logging.getLogger("algoball")
    if not root_logger.handlers:
        setup_logging(config)

    logger.info("AlgoBall Goal Chaser Bot v2")
    logger.info(f"Mode:   {args.mode.upper()}")
    logger.info(f"Match:  {args.home} vs {args.away}")
    logger.info(f"Size:   ${args.size:,.0f}")
    logger.info(f"Source: Polymarket Sports WebSocket (push-based)")
    logger.info("")

    bot = GoalChaserBot(config)

    if bot.setup(args.home, args.away):
        bot.run()
    else:
        logger.error("Setup failed. Check team names — match must be active on Polymarket.")


if __name__ == "__main__":
    main()
