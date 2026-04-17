"""
AlgoBall Bot — Configuration
==============================
All settings loaded from environment variables or .env file.

Required setup:
  - No credentials needed for dry_run / monitor mode
  - For live trading only: POLYMARKET_PRIVATE_KEY=your_wallet_private_key
  - Optional speed boost: add Betfair credentials for faster goal detection
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path

# Load .env file if it exists
ENV_PATH = Path(__file__).parent.parent / ".env"
if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


@dataclass
class BetfairConfig:
    username: str = ""
    password: str = ""
    app_key: str = ""
    # Betfair API endpoints
    login_url: str = "https://identitysso-cert.betfair.com/api/certlogin"
    login_url_interactive: str = "https://identitysso.betfair.com/api/login"
    api_url: str = "https://api.betfair.com/exchange/betting/rest/v1.0"
    stream_url: str = "stream-api.betfair.com"
    stream_port: int = 443

    def __post_init__(self):
        self.username = os.environ.get("BETFAIR_USERNAME", self.username)
        self.password = os.environ.get("BETFAIR_PASSWORD", self.password)
        self.app_key = os.environ.get("BETFAIR_APP_KEY", self.app_key)

    @property
    def is_configured(self) -> bool:
        return bool(self.username and self.password and self.app_key)


@dataclass
class PolymarketConfig:
    gamma_api: str = "https://gamma-api.polymarket.com"
    data_api: str = "https://data-api.polymarket.com"
    clob_api: str = "https://clob.polymarket.com"
    sports_ws: str = "wss://sports-api.polymarket.com/ws"
    private_key: str = ""  # Only needed for live trading

    def __post_init__(self):
        self.private_key = os.environ.get("POLYMARKET_PRIVATE_KEY", self.private_key)

    @property
    def is_configured_for_trading(self) -> bool:
        return bool(self.private_key)


@dataclass
class StrategyConfig:
    position_size: float = 100.0          # Dollars per trade
    cutoff_minute: int = 88               # Stop trading at this match minute
    hold_seconds: float = 30.0            # How long to hold after buying
    dry_run: bool = True                  # If True, log trades but don't place real orders


@dataclass
class Config:
    betfair: BetfairConfig = field(default_factory=BetfairConfig)
    polymarket: PolymarketConfig = field(default_factory=PolymarketConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)

    # Logging
    log_level: str = "INFO"
    log_file: str = "bot/logs/algoball.log"

    def __post_init__(self):
        self.log_level = os.environ.get("LOG_LEVEL", self.log_level)


def setup_logging(config: Config) -> logging.Logger:
    """Configure logging for the bot."""
    log_dir = Path(config.log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("algoball")
    logger.setLevel(getattr(logging, config.log_level.upper()))

    # Console handler
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(console_fmt)
    logger.addHandler(console)

    # File handler (detailed)
    file_handler = logging.FileHandler(config.log_file)
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    return logger
