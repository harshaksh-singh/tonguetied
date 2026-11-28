import pytest

from tonguetied.domains.railway import rules, tools
from tonguetied.domains.railway.rules import calculate_refund


def quote(**kw):
    base = dict(travel_class="SL", ticket_status="CNF", total_fare=1000, passengers=1, hours_before_departure=100)
    return calculate_refund(**{**base, **kw})


def test_confirmed_ticket_windows() -> None:
    assert quote().refund == 880  # > 72 h: flat ₹120
    assert quote(hours_before_departure=72).refund == 750  # 72 h exactly: 25%
    assert quote(hours_before_departure=30).refund == 750
    assert quote(hours_before_departure=24).refund == 500  # 24 h exactly: 50%
    assert quote(hours_before_departure=8).refund == 500  # 8 h exactly: still 50%
    late = quote(hours_before_departure=7.5)
    assert late.refund == 0 and late.tdr_suggested and late.rule == "no_refund_window"


def test_percentage_is_at_least_the_flat_charge() -> None:
    # 25% of ₹400 is ₹100, below 2 passengers x ₹240 flat in 1A
    q = quote(travel_class="1A", total_fare=400, passengers=2, hours_before_departure=40)
    assert q.deduction == 400 and q.refund == 0  # the deduction is capped at the fare
    q = quote(travel_class="1A", total_fare=6000, passengers=2, hours_before_departure=40)
    assert q.deduction == 1500 and q.refund == 4500


def test_flat_charge_is_per_passenger() -> None:
    assert quote(travel_class="3A", total_fare=5000, passengers=3).deduction == 540


def test_rac_wl_and_tatkal() -> None:
    assert quote(ticket_status="RAC", passengers=2).refund == 880  # ₹60 x 2 clerkage
    assert quote(ticket_status="WL", chart_prepared=True, hours_before_departure=2).refund == 1000
    assert quote(ticket_status="WL", hours_before_departure=0.25).refund == 0  # past the 30-minute deadline
    tq = quote(quota="TQ", hours_before_departure=200)
    assert tq.refund == 0 and tq.rule == "tatkal_confirmed"
    assert quote(quota="TQ", ticket_status="WL").refund == 940  # waitlisted Tatkal: clerkage only


def test_bad_inputs_raise() -> None:
    for kw in ({"travel_class": "XX"}, {"total_fare": -1}, {"passengers": 0}, {"hours_before_departure": -1}):
        with pytest.raises(rules.RefundInputError):
            quote(**kw)


def test_rules_are_marked_unverified() -> None:
    assert not rules.ACTIVE_RULES.verified and quote().rules_verified is False


def test_canonical_args_and_same_call() -> None:
    a = {
        "travel_class": "3AC",
        "ticket_status": "confirmed",
        "total_fare": "₹4,500",
        "passengers": 2,
        "hours_before_departure": "48",
    }
    b = {
        "travel_class": "3A",
        "ticket_status": "CNF",
        "total_fare": 4500,
        "passengers": 2,
        "hours_before_departure": 48,
        "quota": "GN",
    }
    assert tools.canonical_args("calculate_refund", a) == tools.canonical_args("calculate_refund", b)
    assert tools.same_call("calculate_refund", a, "calculate_refund", b)
    assert not tools.same_call("calculate_refund", a, "calculate_refund", {**b, "total_fare": 4400})
    assert not tools.same_call("calculate_refund", a, "explain_rule", {"topic": "tatkal"})


def test_execute_reports_errors_to_the_model() -> None:
    assert "error" in tools.execute("calculate_refund", {"travel_class": "SL"})
    assert "error" in tools.execute(
        "calculate_refund",
        {
            "travel_class": "SL",
            "ticket_status": "CNF",
            "total_fare": 100,
            "passengers": 1,
            "hours_before_departure": 10,
            "pnr": "123",
        },
    )
    assert "error" in tools.execute("nope", {})
    assert tools.execute("explain_rule", {"topic": "tatkal"})["topic"] == "tatkal"
    assert tools.execute("check_tdr_eligibility", {"reason": "missed_train"})["eligible"] is False
    ok = tools.execute(
        "calculate_refund",
        {
            "travel_class": "sl",
            "ticket_status": "CNF",
            "total_fare": "dedh hazaar",
            "passengers": 1,
            "hours_before_departure": 100,
        },
    )
    assert ok["refund"] == 1380
