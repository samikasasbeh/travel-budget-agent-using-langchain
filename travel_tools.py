"""Travel calculations exposed as tools to the agent."""

from decimal import Decimal, ROUND_HALF_UP
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

Money = Annotated[float, Field(ge=0, le=1_000_000_000, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=1, le=3650)]


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@tool
def calculate_hotel_cost(nightly_rate: Money, nights: Count, rooms: Count = 1) -> float:
    """Calculate lodging cost from the price per room per night, nights, and rooms."""
    return _money(Decimal(str(nightly_rate)) * nights * rooms)


@tool
def calculate_transport_cost(ticket_price: Money, travelers: Count = 1) -> float:
    """Calculate transport cost from the full ticket price per traveler and traveler count."""
    return _money(Decimal(str(ticket_price)) * travelers)


@tool
def check_budget(costs: Annotated[list[Money], Field(min_length=1)], budget: Money) -> dict:
    """Add the supplied trip costs and compare the total with the budget in the same currency."""
    total = sum((Decimal(str(cost)) for cost in costs), Decimal("0"))
    remaining = Decimal(str(budget)) - total
    return {
        "total": _money(total),
        "budget": _money(Decimal(str(budget))),
        "remaining": _money(remaining),
        "within_budget": remaining >= 0,
    }


TRAVEL_TOOLS = [calculate_hotel_cost, calculate_transport_cost, check_budget]
