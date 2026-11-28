"""Indian Railways cancellation and refund rules as data, and a deterministic refund calculator.

UNVERIFIED. The 2026 schedule below (72 / 24 / 8 hour windows) comes from secondary reporting that agrees on the
windows and percentages but not on the effective date or the minimum charges; no official Railway Board or IRCTC
text could be read when this was written (2026-11-28). The model is trained and graded against this table, so the
benchmark is self-consistent either way, but nothing user-facing may quote these numbers as fact until they are
checked against an official notice (docs/launch-checklist.md).

Not modelled: GST on cancellation charges, Premium Tatkal, partial cancellation of a party ticket, counter tickets,
and anything that needs a PNR lookup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

TravelClass = Literal["1A", "EC", "2A", "FC", "3A", "3E", "CC", "SL", "2S"]
TicketStatus = Literal["CNF", "RAC", "WL"]
Quota = Literal["GN", "TQ"]
TRAVEL_CLASSES: tuple[TravelClass, ...] = ("1A", "EC", "2A", "FC", "3A", "3E", "CC", "SL", "2S")
TICKET_STATUSES: tuple[TicketStatus, ...] = ("CNF", "RAC", "WL")
QUOTAS: tuple[Quota, ...] = ("GN", "TQ")


@dataclass(frozen=True)
class Tier:
    """A cancellation window: more than `above_hours` (and at most the previous tier's bound) before departure.

    Exactly 72 hours falls in the 25% window and exactly 24 hours in the 50% window (the sources say "72 to 24
    hours" and "24 to 8 hours"); exactly 8 hours still gets the 50% refund, as "less than 8 hours" is the no-refund
    window."""

    above_hours: float
    percent: int | None  # deduction as a percentage of the fare (at least the flat charge); None = flat charge only
    refund: bool = True
    inclusive: bool = False  # the window includes `above_hours` itself ("24 to 8 hours" includes exactly 8)


@dataclass(frozen=True)
class RuleSet:
    version: str
    verified: bool
    sources: tuple[str, ...]
    flat_charge: dict[str, int]  # per passenger, by class
    tiers: tuple[Tier, ...]  # ordered from furthest to closest to departure
    rac_wl_clerkage: int  # per passenger
    rac_wl_deadline_minutes: (
        int  # an RAC or waitlisted ticket can be cancelled until this many minutes before departure
    )
    tatkal_confirmed_refund: bool
    notes: tuple[str, ...] = field(default_factory=tuple)


RULES_2026 = RuleSet(
    version="2026-04 (secondary sources, unverified)",
    verified=False,
    sources=(
        "railwise.in/railway-refund-rules (updated 30 Apr 2026): 72/24/8 hour windows, flat charges",
        "railwise.in/new-cancellation-rules-2026: flat charges by class, 'w.e.f. 1 April 2026'",
        "goodreturns.in (25 Mar 2026): 72/24/8 hour windows, phased from 1-15 April 2026",
        "Railway Passengers (Cancellation of Tickets and Refund of Fare) Rules, 2015: flat charges for FC and 3E, "
        "clerkage and the 30-minute RAC/WL deadline, assumed unchanged",
    ),
    flat_charge={"1A": 240, "EC": 240, "2A": 200, "FC": 200, "3A": 180, "3E": 180, "CC": 180, "SL": 120, "2S": 60},
    tiers=(
        Tier(above_hours=72, percent=None),
        Tier(above_hours=24, percent=25),
        Tier(above_hours=8, percent=50, inclusive=True),
        Tier(above_hours=0, percent=None, refund=False, inclusive=True),
    ),
    rac_wl_clerkage=60,
    rac_wl_deadline_minutes=30,
    tatkal_confirmed_refund=False,
    notes=(
        "One source puts the minimum charge on the 25% and 50% tiers at ₹240 for every class; this table uses the "
        "class flat charge as the minimum, as the 2015 rules did.",
        "One source gives EC a ₹180 flat charge; this table keeps the 2015 grouping of EC with 1A at ₹240.",
        "GST on cancellation charges is not modelled.",
    ),
)

ACTIVE_RULES = RULES_2026


class RefundInputError(ValueError):
    """The inputs cannot describe a ticket (a negative fare, no passengers, an unknown class)."""


@dataclass(frozen=True)
class RefundQuote:
    refund: int
    deduction: int
    total_fare: int
    passengers: int
    rule: str  # a short machine-readable name for the rule that applied
    explanation: str
    tdr_suggested: bool
    rules_version: str
    rules_verified: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _round_rupees(x: Decimal) -> int:
    return int(x.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def calculate_refund(
    *,
    travel_class: str,
    ticket_status: str,
    total_fare: int | Decimal,
    passengers: int,
    hours_before_departure: float,
    quota: str = "GN",
    chart_prepared: bool = False,
    rules: RuleSet = ACTIVE_RULES,
) -> RefundQuote:
    """The refund for cancelling a whole e-ticket `hours_before_departure` before the scheduled departure."""
    if travel_class not in rules.flat_charge:
        raise RefundInputError(f"unknown travel class {travel_class!r}")
    if ticket_status not in TICKET_STATUSES:
        raise RefundInputError(f"unknown ticket status {ticket_status!r}")
    if quota not in QUOTAS:
        raise RefundInputError(f"unknown quota {quota!r}")
    fare = Decimal(total_fare)
    if fare < 0 or fare != fare.to_integral_value():
        raise RefundInputError("total_fare must be a whole number of rupees, at least 0")
    if passengers < 1 or passengers > 6:
        raise RefundInputError("an e-ticket has 1 to 6 passengers")
    if hours_before_departure < 0:
        raise RefundInputError("the train has already left: cancellation is not possible, file a TDR instead")
    fare_int = int(fare)

    def quote(deduction: int, rule: str, explanation: str, tdr: bool = False) -> RefundQuote:
        deduction = min(max(deduction, 0), fare_int)
        return RefundQuote(
            refund=fare_int - deduction,
            deduction=deduction,
            total_fare=fare_int,
            passengers=passengers,
            rule=rule,
            explanation=explanation,
            tdr_suggested=tdr,
            rules_version=rules.version,
            rules_verified=rules.verified,
        )

    if ticket_status in ("RAC", "WL"):
        if ticket_status == "WL" and chart_prepared:
            return quote(0, "wl_after_chart", "A waitlisted e-ticket still waitlisted at charting is refunded in full.")
        if hours_before_departure * 60 < rules.rac_wl_deadline_minutes:
            return quote(
                fare_int,
                "rac_wl_too_late",
                f"An {ticket_status} ticket can be cancelled up to {rules.rac_wl_deadline_minutes} minutes before "
                "departure; after that there is no refund except through a TDR.",
                tdr=True,
            )
        return quote(
            rules.rac_wl_clerkage * passengers,
            "rac_wl_clerkage",
            f"{ticket_status} tickets are refunded minus a clerkage charge of ₹{rules.rac_wl_clerkage} per passenger.",
        )

    if quota == "TQ" and not rules.tatkal_confirmed_refund:
        return quote(
            fare_int, "tatkal_confirmed", "A confirmed Tatkal ticket gets no refund on cancellation.", tdr=True
        )

    flat = rules.flat_charge[travel_class] * passengers
    upper: float | None = None
    for tier in rules.tiers:
        h = hours_before_departure
        if h > tier.above_hours or (tier.inclusive and h >= tier.above_hours):
            window = (
                f"more than {tier.above_hours:g} hours"
                if upper is None
                else (
                    f"between {tier.above_hours:g} and {upper:g} hours"
                    if tier.above_hours
                    else f"less than {upper:g} hours"
                )
            )
            if not tier.refund:
                return quote(
                    fare_int,
                    "no_refund_window",
                    f"A confirmed ticket cancelled {window} before departure gets no refund.",
                    tdr=True,
                )
            if tier.percent is None:
                return quote(
                    flat,
                    f"flat_over_{tier.above_hours:g}h",
                    f"Cancelled {window} before departure: a flat charge of "
                    f"₹{rules.flat_charge[travel_class]} per passenger.",
                )
            pct = _round_rupees(fare * tier.percent / 100)
            return quote(
                max(pct, flat),
                f"pct{tier.percent}_over_{tier.above_hours:g}h",
                f"Cancelled {window} before departure: {tier.percent}% of the fare is deducted "
                f"(at least the flat charge of ₹{rules.flat_charge[travel_class]} per passenger).",
            )
        upper = tier.above_hours
    raise AssertionError("the last tier covers every non-negative time")  # pragma: no cover


# --- policy explanations and TDR reasons ---------------------------------------------------------------------------

RULE_TOPICS = ("tatkal", "rac", "waitlist", "tdr", "cancellation_windows", "chart")

TDR_REASONS: dict[str, tuple[bool, str]] = {
    "train_late_over_3h": (True, "Train delayed by more than 3 hours and the passenger did not travel."),
    "lower_class_travel": (True, "Travelled in a lower class than booked because of non-availability."),
    "train_diverted": (True, "Train diverted and the passenger could not reach the destination or did not travel."),
    "train_terminated_short": (True, "Train terminated short of the destination."),
    "ac_failure": (True, "AC failure in an AC coach."),
    "party_partially_confirmed": (
        True,
        "Party ticket where some passengers were confirmed and others not, and none travelled.",
    ),
    "missed_train": (False, "Missing the train is not a TDR reason on its own; no refund after departure."),
    "changed_plans": (False, "A change of plans is not a TDR reason; cancel before the no-refund window instead."),
}


def explain_rule(topic: str, rules: RuleSet = ACTIVE_RULES) -> dict[str, object]:
    if topic not in RULE_TOPICS:
        raise RefundInputError(f"unknown topic {topic!r}")
    texts = {
        "tatkal": "Confirmed Tatkal tickets get no refund on cancellation. A waitlisted Tatkal ticket that is not "
        "confirmed is refunded in full.",
        "rac": f"RAC tickets can be cancelled up to {rules.rac_wl_deadline_minutes} minutes before departure, minus "
        f"₹{rules.rac_wl_clerkage} clerkage per passenger.",
        "waitlist": "A waitlisted e-ticket still waitlisted when the chart is prepared is cancelled automatically and "
        f"refunded in full; cancelled earlier, ₹{rules.rac_wl_clerkage} clerkage per passenger is deducted.",
        "tdr": "When no refund is due on cancellation but the passenger did not travel for a valid reason (a late, "
        "diverted or short-terminated train, AC failure, travelling in a lower class), file a TDR online.",
        "cancellation_windows": "Confirmed tickets: more than 72 hours before departure, a flat charge per passenger; "
        "72 to 24 hours, 25% of the fare; 24 to 8 hours, 50% of the fare (each at least the flat charge); less than "
        "8 hours, no refund.",
        "chart": "Online cancellation of a waitlisted ticket is not possible after the chart is prepared; it is "
        "refunded automatically.",
    }
    return {"topic": topic, "rule": texts[topic], "rules_version": rules.version, "rules_verified": rules.verified}


def check_tdr_eligibility(reason: str) -> dict[str, object]:
    if reason not in TDR_REASONS:
        raise RefundInputError(f"unknown reason {reason!r}")
    eligible, note = TDR_REASONS[reason]
    return {"reason": reason, "eligible": eligible, "note": note}
