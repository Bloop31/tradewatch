"""Rule tests built from hand-made event sequences (no simulator involved)."""

from tradewatch.bus.bus import InMemoryBus
from tradewatch.common import topics
from tradewatch.common.clock import seconds
from tradewatch.common.config import load_rules_config
from tradewatch.common.schemas import Alert, OrderType, Side, TimeInForce
from tradewatch.detection.rule_engine import RuleEngine
from tradewatch.orderbook.engine import MatchingEngine


class Harness:
    """A matching engine wired to a RuleEngine, with a manual clock."""

    def __init__(self) -> None:
        self.bus = InMemoryBus()
        self.alerts: list[Alert] = []
        self.bus.subscribe(topics.ALERTS, self.alerts.append)  # type: ignore[arg-type]
        RuleEngine(self.bus, load_rules_config(), "TWX")
        self.eng = MatchingEngine("TWX")
        self.t = 0

    def submit(self, acct: str, side: Side, qty: int, price: int | None, owner: str | None = None,
               tif: TimeInForce = TimeInForce.GTC) -> str:
        res = self.eng.submit(ts=self.t, account_id=acct, owner_id=owner or acct, side=side,
                              qty=qty, price_ticks=price, tif=tif,
                              order_type=OrderType.LIMIT if price else OrderType.MARKET)
        for e in res.events:
            self.bus.publish(topics.TRADES if hasattr(e, "trade_id") else topics.ORDERS, e)
        return res.events[0].order_id  # type: ignore[union-attr]

    def cancel(self, oid: str) -> None:
        ev = self.eng.cancel(oid, self.t)
        assert ev is not None
        self.bus.publish(topics.ORDERS, ev)

    def tick(self, secs: float) -> None:
        """Advance time, publishing a snapshot every 100 ms."""
        for _ in range(int(secs * 10)):
            self.bus.publish(topics.BOOK, self.eng.book.snapshot(self.t, "TWX"))
            self.t += seconds(0.1)

    def seed_book(self) -> None:
        for i in range(5):
            self.submit("MM", Side.BUY, 50, 99 - i)
            self.submit("MM", Side.SELL, 50, 101 + i)
        self.tick(0.2)


def test_spoofing_detected() -> None:
    h = Harness()
    h.seed_book()
    spoof = h.submit("SPF", Side.BUY, 300, 98)  # 6x median level size, 1 tick behind best
    h.tick(0.4)
    h.submit("SPF", Side.SELL, 10, 99, tif=TimeInForce.IOC)  # genuine trade, other side
    h.tick(0.6)
    h.cancel(spoof)
    h.tick(1.5)
    assert [a.rule_id for a in h.alerts] == ["SPOOF-001"]


def test_big_cancel_without_opposite_trade_is_not_spoofing() -> None:
    """The InstitutionalSeller hard negative: big order pulled, no trade on the other side."""
    h = Harness()
    h.seed_book()
    big = h.submit("INST", Side.SELL, 300, 101)
    h.tick(1.0)
    h.cancel(big)
    h.tick(1.5)
    assert h.alerts == []


def test_layering_detected_and_not_double_counted_as_spoofing() -> None:
    h = Harness()
    h.seed_book()
    ladder = [h.submit("LYR", Side.BUY, 120, 98 - i) for i in range(5)]
    h.tick(0.5)
    h.submit("LYR", Side.SELL, 8, 99, tif=TimeInForce.IOC)
    h.tick(1.0)
    for oid in ladder:
        h.cancel(oid)
    h.tick(1.5)
    assert [a.rule_id for a in h.alerts] == ["LAYER-001"]


def test_two_sided_ladder_is_quoting_not_layering() -> None:
    h = Harness()
    h.seed_book()
    orders = [h.submit("MM2", side, 120, (98 - i) if side is Side.BUY else (102 + i))
              for i in range(5) for side in (Side.BUY, Side.SELL)]
    h.submit("MM2", Side.SELL, 8, 99, tif=TimeInForce.IOC)
    h.tick(1.0)
    for oid in orders:
        h.cancel(oid)
    h.tick(1.5)
    assert h.alerts == []


def test_wash_same_owner() -> None:
    h = Harness()
    h.seed_book()
    h.submit("W1", Side.SELL, 10, 100, owner="X")
    h.submit("W2", Side.BUY, 10, 100, owner="X", tif=TimeInForce.IOC)
    assert [a.rule_id for a in h.alerts] == ["WASH-001"]
    assert h.alerts[0].counterparty_account_id == "W2"


def test_wash_collusive_round_trips() -> None:
    h = Harness()
    h.seed_book()
    for i in range(6):
        seller, buyer = ("C1", "C2") if i % 2 == 0 else ("C2", "C1")
        h.submit(seller, Side.SELL, 10, 100)
        h.submit(buyer, Side.BUY, 10, 100, tif=TimeInForce.IOC)
        h.tick(1.0)
    assert [a.rule_id for a in h.alerts] == ["WASH-002"]


def test_one_directional_pair_is_not_wash() -> None:
    """FrequentPair hard negative: same two accounts, but real position change."""
    h = Harness()
    h.seed_book()
    for _ in range(6):
        h.submit("PB", Side.SELL, 10, 100)
        h.submit("PA", Side.BUY, 10, 100, tif=TimeInForce.IOC)
        h.tick(1.0)
    assert h.alerts == []
