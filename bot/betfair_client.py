"""
AlgoBall Bot — Betfair Streaming Client
=========================================
Connects to the Betfair Streaming API to detect market suspensions
(the fastest free signal that a goal has been scored).

Architecture:
  1. Login to Betfair via interactive login API → get session token
  2. Find the Match Odds market for the target match
  3. Connect to streaming API via SSL socket
  4. Subscribe to market status changes
  5. When status flips ACTIVE → SUSPENDED → fire callback

The Betfair streaming protocol is a line-delimited JSON protocol over TLS.
"""

import json
import socket
import ssl
import time
import logging
import threading
import requests
from typing import Callable, Optional
from dataclasses import dataclass

from bot.config import BetfairConfig

logger = logging.getLogger("algoball.betfair")


@dataclass
class BetfairMarket:
    """A Betfair market we're monitoring."""
    market_id: str
    market_name: str
    event_name: str
    status: str = "UNKNOWN"  # ACTIVE, SUSPENDED, CLOSED, etc.
    last_status_change: float = 0.0


class BetfairClient:
    """
    Connects to Betfair and monitors Match Odds markets for suspensions.

    Usage:
        client = BetfairClient(config)
        client.login()
        market_id = client.find_match_odds_market("Bayern Munich", "Real Madrid")
        client.on_suspension = my_callback_function
        client.start_streaming([market_id])
    """

    def __init__(self, config: BetfairConfig):
        self.config = config
        self.session_token: Optional[str] = None
        self.markets: dict[str, BetfairMarket] = {}
        self.on_suspension: Optional[Callable[[BetfairMarket], None]] = None
        self.on_reopen: Optional[Callable[[BetfairMarket], None]] = None
        self._stream_socket: Optional[ssl.SSLSocket] = None
        self._stream_thread: Optional[threading.Thread] = None
        self._running = False
        self._connection_id: Optional[str] = None
        self._request_id = 0

    # ──────────────────────────────────────────────────────
    # Authentication
    # ──────────────────────────────────────────────────────
    def login(self) -> bool:
        """Login to Betfair using the interactive login endpoint."""
        if not self.config.is_configured:
            logger.error("Betfair credentials not configured. Set BETFAIR_USERNAME, "
                         "BETFAIR_PASSWORD, and BETFAIR_APP_KEY environment variables.")
            return False

        logger.info("Logging in to Betfair...")

        try:
            resp = requests.post(
                self.config.login_url_interactive,
                headers={
                    "X-Application": self.config.app_key,
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                data={
                    "username": self.config.username,
                    "password": self.config.password,
                },
                timeout=15,
            )
            data = resp.json()

            if data.get("status") == "SUCCESS":
                self.session_token = data["token"]
                logger.info("Betfair login successful")
                return True
            else:
                logger.error(f"Betfair login failed: {data.get('error', 'unknown error')}")
                return False

        except Exception as e:
            logger.error(f"Betfair login error: {e}")
            return False

    # ──────────────────────────────────────────────────────
    # Market discovery
    # ──────────────────────────────────────────────────────
    def _api_request(self, method: str, params: dict) -> Optional[list]:
        """Make a Betfair API-NG request."""
        url = f"{self.config.api_url}/{method}/"
        headers = {
            "X-Application": self.config.app_key,
            "X-Authentication": self.session_token,
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(url, headers=headers, json={"filter": params.get("filter", {}),
                                                              **{k: v for k, v in params.items() if k != "filter"}},
                                 timeout=15)
            return resp.json()
        except Exception as e:
            logger.error(f"Betfair API error ({method}): {e}")
            return None

    def find_match_odds_market(self, team_a: str, team_b: str) -> Optional[str]:
        """
        Find the Match Odds market ID for a specific football match.

        Args:
            team_a: Name of one team (partial match OK)
            team_b: Name of the other team (partial match OK)

        Returns:
            Betfair market ID string, or None if not found
        """
        logger.info(f"Searching for Match Odds market: {team_a} vs {team_b}")

        # Search for events matching the team names
        events = self._api_request("listEvents", {
            "filter": {
                "eventTypeIds": ["1"],  # 1 = Soccer
                "textQuery": f"{team_a} {team_b}",
            }
        })

        if not events:
            logger.warning("No events found")
            return None

        # Find the most relevant event
        target_event_id = None
        for event in events:
            name = event.get("event", {}).get("name", "").lower()
            if (team_a.lower()[:6] in name and team_b.lower()[:6] in name):
                target_event_id = event["event"]["id"]
                logger.info(f"Found event: {event['event']['name']} (ID: {target_event_id})")
                break

        if not target_event_id:
            # Use first result
            if events:
                target_event_id = events[0]["event"]["id"]
                logger.info(f"Using first event: {events[0]['event']['name']}")
            else:
                return None

        # Find Match Odds market for this event
        markets = self._api_request("listMarketCatalogue", {
            "filter": {
                "eventIds": [target_event_id],
                "marketTypeCodes": ["MATCH_ODDS"],
            },
            "maxResults": 5,
            "marketProjection": ["EVENT", "MARKET_DESCRIPTION"],
        })

        if not markets:
            logger.warning("No Match Odds market found")
            return None

        market = markets[0]
        market_id = market["marketId"]
        event_name = market.get("event", {}).get("name", "Unknown")

        self.markets[market_id] = BetfairMarket(
            market_id=market_id,
            market_name="Match Odds",
            event_name=event_name,
            status="UNKNOWN",
        )

        logger.info(f"Found Match Odds market: {market_id} ({event_name})")
        return market_id

    def find_live_football_markets(self) -> list[str]:
        """Find all live (in-play) football Match Odds markets."""
        logger.info("Searching for live football Match Odds markets...")

        markets = self._api_request("listMarketCatalogue", {
            "filter": {
                "eventTypeIds": ["1"],  # Soccer
                "marketTypeCodes": ["MATCH_ODDS"],
                "inPlayOnly": True,
            },
            "maxResults": 50,
            "marketProjection": ["EVENT", "COMPETITION"],
        })

        if not markets:
            return []

        market_ids = []
        for m in markets:
            mid = m["marketId"]
            event_name = m.get("event", {}).get("name", "Unknown")
            comp = m.get("competition", {}).get("name", "")

            self.markets[mid] = BetfairMarket(
                market_id=mid,
                market_name="Match Odds",
                event_name=event_name,
            )
            market_ids.append(mid)
            logger.debug(f"  Live market: {event_name} [{comp}] ({mid})")

        logger.info(f"Found {len(market_ids)} live football markets")
        return market_ids

    # ──────────────────────────────────────────────────────
    # Streaming API
    # ──────────────────────────────────────────────────────
    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _send_stream_message(self, message: dict):
        """Send a JSON message to the Betfair stream."""
        line = json.dumps(message) + "\r\n"
        self._stream_socket.sendall(line.encode("utf-8"))
        logger.debug(f"STREAM SEND: {json.dumps(message)[:200]}")

    def _read_stream_line(self) -> Optional[dict]:
        """Read one line from the Betfair stream."""
        buffer = b""
        while self._running:
            try:
                chunk = self._stream_socket.recv(1)
                if not chunk:
                    return None
                buffer += chunk
                if buffer.endswith(b"\r\n") or buffer.endswith(b"\n"):
                    line = buffer.decode("utf-8").strip()
                    if line:
                        return json.loads(line)
                    buffer = b""
            except socket.timeout:
                continue
            except Exception as e:
                logger.error(f"Stream read error: {e}")
                return None
        return None

    def start_streaming(self, market_ids: list[str]):
        """
        Start streaming market status changes for the given market IDs.
        Runs in a background thread.
        """
        if not self.session_token:
            logger.error("Not logged in. Call login() first.")
            return

        self._running = True
        self._stream_thread = threading.Thread(
            target=self._stream_loop, args=(market_ids,), daemon=True
        )
        self._stream_thread.start()
        logger.info(f"Streaming started for {len(market_ids)} markets")

    def _stream_loop(self, market_ids: list[str]):
        """Main streaming loop (runs in background thread)."""
        try:
            # Connect via TLS
            logger.info(f"Connecting to Betfair stream: {self.config.stream_url}:{self.config.stream_port}")
            raw_socket = socket.create_connection(
                (self.config.stream_url, self.config.stream_port), timeout=30
            )
            context = ssl.create_default_context()
            self._stream_socket = context.wrap_socket(
                raw_socket, server_hostname=self.config.stream_url
            )
            self._stream_socket.settimeout(5.0)

            # Read connection message
            conn_msg = self._read_stream_line()
            if conn_msg:
                self._connection_id = conn_msg.get("connectionId")
                logger.info(f"Stream connected: {self._connection_id}")

            # Authenticate
            self._send_stream_message({
                "op": "authentication",
                "id": self._next_id(),
                "appKey": self.config.app_key,
                "session": self.session_token,
            })

            auth_resp = self._read_stream_line()
            if auth_resp and auth_resp.get("statusCode") == "SUCCESS":
                logger.info("Stream authenticated")
            else:
                logger.error(f"Stream auth failed: {auth_resp}")
                return

            # Subscribe to market changes (status only — minimal bandwidth)
            self._send_stream_message({
                "op": "marketSubscription",
                "id": self._next_id(),
                "marketFilter": {"marketIds": market_ids},
                "marketDataFilter": {"fields": ["EX_MARKET_DEF"]},
            })

            # Process incoming messages
            while self._running:
                msg = self._read_stream_line()
                if msg is None:
                    continue
                self._handle_stream_message(msg)

        except Exception as e:
            logger.error(f"Stream error: {e}")
        finally:
            if self._stream_socket:
                self._stream_socket.close()
            logger.info("Stream disconnected")

    def _handle_stream_message(self, msg: dict):
        """Process a message from the Betfair stream."""
        op = msg.get("op")

        if op == "mcm":  # Market change message
            for mc in msg.get("mc", []):
                market_id = mc.get("id")
                market_def = mc.get("marketDefinition", {})

                if not market_def:
                    continue

                new_status = market_def.get("status", "")
                in_play = market_def.get("inPlay", False)

                if market_id in self.markets:
                    market = self.markets[market_id]
                    old_status = market.status

                    if old_status != new_status:
                        now = time.time()
                        logger.info(
                            f"MARKET STATUS CHANGE: {market.event_name} | "
                            f"{old_status} → {new_status} | inPlay={in_play}"
                        )

                        market.status = new_status
                        market.last_status_change = now

                        # Fire callbacks
                        if new_status == "SUSPENDED" and old_status == "ACTIVE":
                            logger.warning(
                                f"⚡ SUSPENSION DETECTED: {market.event_name} "
                                f"(possible goal!)"
                            )
                            if self.on_suspension:
                                self.on_suspension(market)

                        elif new_status == "ACTIVE" and old_status == "SUSPENDED":
                            logger.info(f"Market reopened: {market.event_name}")
                            if self.on_reopen:
                                self.on_reopen(market)

        elif op == "status":
            status_code = msg.get("statusCode")
            if status_code != "SUCCESS":
                logger.warning(f"Stream status: {msg}")

    def stop(self):
        """Stop the streaming connection."""
        self._running = False
        if self._stream_thread:
            self._stream_thread.join(timeout=5)
        logger.info("Betfair client stopped")
