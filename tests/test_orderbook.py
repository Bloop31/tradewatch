"""Matching engine tests: priority, partial fills, cancels, STP, and invariants."""

from hypothesis import given, settings
from hypothesis import strategies as st

from tradewatch.common.schemas import Action, OrderEvent, OrderType, Side, TimeInForce, Trade
from tradewatch.orderbook.engine import MatchingEngine


def trades(events: list[OrderEvent | Trade]) -> list[Trade]:
    return [e for e in events if isinstance(e, Trade)]


def test_resting_limit_order_sets_best_prices() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.BUY, qty=10, price_ticks=99)
    eng.submit(ts=2, account_id="B", owner_id="B", side=Side.SELL, qty=10, price_ticks=101)
    assert eng.book.best_bid() == 99
    assert eng.book.best_ask() == 101


def test_price_priority_best_price_fills_first() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.SELL, qty=5, price_ticks=102)
    eng.submit(ts=2, account_id="B", owner_id="B", side=Side.SELL, qty=5, price_ticks=101)
    res = eng.submit(ts=3, account_id="C", owner_id="C", side=Side.BUY, qty=5, price_ticks=105)
    (t,) = trades(res.events)
    assert t.price_ticks == 101 and t.sell_account_id == "B"


def test_time_priority_within_level() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.SELL, qty=5, price_ticks=101)
    eng.submit(ts=2, account_id="B", owner_id="B", side=Side.SELL, qty=5, price_ticks=101)
    res = eng.submit(ts=3, account_id="C", owner_id="C", side=Side.BUY, qty=5, price_ticks=101)
    assert trades(res.events)[0].sell_account_id == "A"


def test_partial_fill_rests_remainder() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.SELL, qty=4, price_ticks=101)
    res = eng.submit(ts=2, account_id="B", owner_id="B", side=Side.BUY, qty=10, price_ticks=101)
    assert res.filled_qty == 4 and res.resting
    assert eng.book.best_bid() == 101
    assert eng.book.levels(Side.BUY)[0] == (101, 6)


def test_trade_happens_at_resting_price() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.SELL, qty=5, price_ticks=101)
    res = eng.submit(ts=2, account_id="B", owner_id="B", side=Side.BUY, qty=5, price_ticks=110)
    assert trades(res.events)[0].price_ticks == 101


def test_market_order_remainder_is_cancelled_not_rested() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="A", side=Side.SELL, qty=3, price_ticks=101)
    res = eng.submit(ts=2, account_id="B", owner_id="B", side=Side.BUY, qty=10,
                     order_type=OrderType.MARKET)
    assert res.filled_qty == 3 and not res.resting
    last = res.events[-1]
    assert isinstance(last, OrderEvent) and last.action is Action.CANCEL and last.qty == 7
    assert eng.book.best_bid() is None


def test_ioc_limit_does_not_rest() -> None:
    eng = MatchingEngine("TWX")
    res = eng.submit(ts=1, account_id="A", owner_id="A", side=Side.BUY, qty=5, price_ticks=100,
                     tif=TimeInForce.IOC)
    assert not res.resting and len(eng.book) == 0


def test_cancel_removes_order_and_reports_remaining() -> None:
    eng = MatchingEngine("TWX")
    res = eng.submit(ts=1, account_id="A", owner_id="A", side=Side.BUY, qty=10, price_ticks=99)
    oid = res.events[0].order_id  # type: ignore[union-attr]
    ev = eng.cancel(oid, ts=2)
    assert ev is not None and ev.qty == 10 and eng.book.best_bid() is None
    assert eng.cancel(oid, ts=3) is None  # second cancel is a no-op


def test_self_trade_prevention_same_account() -> None:
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="A", owner_id="X", side=Side.SELL, qty=5, price_ticks=101)
    res = eng.submit(ts=2, account_id="A", owner_id="X", side=Side.BUY, qty=5, price_ticks=101)
    assert trades(res.events) == []
    assert eng.book.best_ask() == 101 and eng.book.best_bid() is None  # book never crossed


def test_same_owner_different_accounts_can_trade() -> None:
    """Account-level STP lets wash trades through; the detector must catch them."""
    eng = MatchingEngine("TWX")
    eng.submit(ts=1, account_id="W1", owner_id="X", side=Side.SELL, qty=5, price_ticks=101)
    res = eng.submit(ts=2, account_id="W2", owner_id="X", side=Side.BUY, qty=5, price_ticks=101)
    (t,) = trades(res.events)
    assert t.buy_owner_id == t.sell_owner_id == "X"


order_strategy = st.tuples(
    st.sampled_from(["A", "B", "C"]),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=95, max_value=105),
    st.booleans(),  # market order?
)


@settings(max_examples=200, deadline=None)
@given(st.lists(order_strategy, min_size=1, max_size=60))
def test_invariants_hold_for_random_order_flow(
    orders: list[tuple[str, Side, int, int, bool]],
) -> None:
    eng = MatchingEngine("TWX")
    submitted = filled = cancelled = 0
    for ts, (acct, side, qty, price, is_mkt) in enumerate(orders):
        res = eng.submit(
            ts=ts, account_id=acct, owner_id=acct, side=side, qty=qty,
            order_type=OrderType.MARKET if is_mkt else OrderType.LIMIT,
            price_ticks=None if is_mkt else price,
        )
        submitted += qty
        for e in res.events:
            if isinstance(e, Trade):
                filled += 2 * e.qty  # each trade consumes qty from both sides
                assert e.buy_account_id != e.sell_account_id
            elif e.action is Action.CANCEL:
                cancelled += e.qty
        bb, ba = eng.book.best_bid(), eng.book.best_ask()
        assert bb is None or ba is None or bb < ba  # the book is never crossed
    resting = sum(q for _, q in eng.book.levels(Side.BUY, 1000)) + sum(
        q for _, q in eng.book.levels(Side.SELL, 1000))
    assert submitted == filled + cancelled + resting  # quantity is conserved
