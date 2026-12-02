"""Event and record schemas shared by every component.

Every event that flows through the EventBus is one of these Pydantic models.
The same field names are used in SQLite, so a row and an event look alike.
Field names on Order match the pre-trade risk service so the two can connect later.
"""

from __future__ import annotations

import uuid
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


def new_id() -> str:
    return uuid.uuid4().hex[:16]


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(StrEnum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class Action(StrEnum):
    NEW = "NEW"
    CANCEL = "CANCEL"


class TimeInForce(StrEnum):
    GTC = "GTC"  # good till cancelled: rests in the book
    IOC = "IOC"  # immediate or cancel: whatever doesn't fill is dropped


class Pattern(StrEnum):
    SPOOFING = "spoofing"
    LAYERING = "layering"
    WASH_TRADE = "wash_trade"
    ANOMALY = "anomaly"


class Severity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Event(BaseModel):
    """Base for all bus events: immutable once created."""

    model_config = ConfigDict(frozen=True)


class OrderEvent(Event):
    event_id: str = Field(default_factory=new_id)
    ts: int  # simulated time, nanoseconds
    symbol: str
    order_id: str
    account_id: str
    owner_id: str  # beneficial owner (KYC); needed for wash-trade detection
    action: Action
    side: Side
    order_type: OrderType
    price_ticks: int | None  # None for market orders
    qty: int  # NEW: order size. CANCEL: quantity removed from the book
    tif: TimeInForce = TimeInForce.GTC


class Trade(Event):
    trade_id: str = Field(default_factory=new_id)
    ts: int
    symbol: str
    price_ticks: int
    qty: int
    buy_order_id: str
    sell_order_id: str
    buy_account_id: str
    sell_account_id: str
    buy_owner_id: str
    sell_owner_id: str
    aggressor_side: Side


class BookSnapshot(Event):
    ts: int
    symbol: str
    bids: list[tuple[int, int]]  # [(price_ticks, qty)], best first, up to 10 levels
    asks: list[tuple[int, int]]
    best_bid: int | None
    best_ask: int | None
    mid: float | None
    spread_ticks: int | None
    imbalance_l5: float  # (bid_qty_top5 - ask_qty_top5) / (sum), in [-1, 1]


class Label(Event):
    """Ground truth emitted by a manipulator. Detectors never subscribe to this."""

    episode_id: str = Field(default_factory=new_id)
    pattern: Pattern
    variant: str | None = None  # e.g. "same_owner" / "collusive" for wash trades
    symbol: str
    account_ids: list[str]
    start_ts: int
    end_ts: int
    order_ids: list[str] = Field(default_factory=list)
    trade_ids: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    metrics: dict[str, float]
    order_ids: list[str] = Field(default_factory=list)
    trade_ids: list[str] = Field(default_factory=list)


class Alert(Event):
    alert_id: str = Field(default_factory=new_id)
    created_ts: int
    symbol: str
    account_id: str
    counterparty_account_id: str | None = None  # set for wash-trade pairs
    pattern: Pattern
    detector: str  # "rule" | "iforest" | "autoencoder"
    rule_id: str | None
    severity: Severity
    score: float
    window_start: int
    window_end: int
    evidence: Evidence


class Citation(BaseModel):
    chunk_id: str
    source: str
    article: str
    excerpt: str


class Narrative(Event):
    alert_id: str
    pattern: Pattern
    severity: Severity
    evidence_points: list[str]
    citations: list[Citation]
    narrative: str
    model: str
    prompt_version: str
    fallback_used: bool
    generated_at: int  # wall-clock unix seconds
