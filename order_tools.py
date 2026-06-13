"""
tools/order_tools.py
====================
Mock order lookup tools that simulate an e-commerce backend API.
Orders are loaded from the Faker-generated orders.json file.

Design: We use @tool decorated functions (LangChain pattern from Lab 6) so these
can be bound to an LLM with bind_tools() for reactive tool calling. The Order
Lookup Agent uses these via a ToolNode.
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from loguru import logger

ORDERS_DB_PATH = os.getenv("ORDERS_DB_PATH", "./data/orders.json")

# ── Load order database at module level (acts as mock DB) ────────────────────
def _load_orders() -> dict:
    path = Path(ORDERS_DB_PATH)
    if not path.exists():
        logger.error(f"Orders database not found at {path}. Run: python data/generate_orders.py")
        return {}
    with open(path) as f:
        orders_list = json.load(f)
    # Index by order_id for O(1) lookup
    return {o["order_id"]: o for o in orders_list}

_ORDERS_DB: dict = {}

def get_orders_db() -> dict:
    global _ORDERS_DB
    if not _ORDERS_DB:
        _ORDERS_DB = _load_orders()
    return _ORDERS_DB


# ── Tool definitions ──────────────────────────────────────────────────────────

@tool
def lookup_order_by_id(order_id: str) -> str:
    """
    Look up a customer's order by its order ID (e.g. NM-202501-10023).
    Returns order status, items, tracking number, and delivery information.
    Use this tool when the customer provides their order ID.
    """
    db = get_orders_db()
    order_id = order_id.strip().upper()
    order = db.get(order_id)

    if not order:
        return f"Order '{order_id}' was not found in our system. Please verify the order ID and try again."

    # Build a structured summary for the LLM to read
    items_summary = ", ".join(
        f"{item['quantity']}x {item['name']} (${item['subtotal']:.2f})"
        for item in order["items"]
    )

    result = f"""ORDER FOUND: {order['order_id']}
Customer: {order['customer_name']}
Order Date: {order['order_date']}
Status: {order['status'].upper().replace('_', ' ')}
Items: {items_summary}
Total: ${order['total_amount']:.2f}"""

    if order.get("tracking_number"):
        result += f"\nCarrier: {order['carrier']} | Tracking: {order['tracking_number']}"
    if order.get("estimated_delivery"):
        result += f"\nEstimated Delivery: {order['estimated_delivery']}"
    if order.get("delivery_date") and order["status"] == "delivered":
        result += f"\nDelivered On: {order['delivery_date']}"
    if order.get("return_reason"):
        result += f"\nReturn Reason: {order['return_reason']} | Return Status: {order.get('return_status', 'N/A')}"
    if order.get("cancellation_reason"):
        result += f"\nCancellation Reason: {order['cancellation_reason']}"

    result += f"\nShipping To: {order['shipping_address']['city']}, {order['shipping_address']['state']}"
    return result


@tool
def check_return_eligibility(order_id: str) -> str:
    """
    Check whether an order is eligible for return based on NovaMart's 30-day return policy.
    Returns eligibility status and the reason if ineligible.
    Use this tool before processing or promising a return to the customer.
    """
    from datetime import datetime, timedelta

    db = get_orders_db()
    order_id = order_id.strip().upper()
    order = db.get(order_id)

    if not order:
        return f"Order '{order_id}' not found. Cannot check return eligibility."

    status = order["status"]
    if status == "cancelled":
        return f"Order {order_id} was cancelled. No return is needed — any charge has been voided."
    if status in ("processing", "in_transit"):
        return (f"Order {order_id} has not been delivered yet (status: {status}). "
                "Returns can only be initiated after delivery.")
    if status == "returned":
        return f"Order {order_id} has already been returned."

    # Check 30-day window from delivery date
    delivery_date_str = order.get("delivery_date")
    if not delivery_date_str:
        return f"Order {order_id} has no recorded delivery date. Please contact support."

    delivery_date = datetime.strptime(delivery_date_str, "%Y-%m-%d")
    days_since    = (datetime.now() - delivery_date).days
    return_window = 30

    if days_since > return_window:
        return (
            f"Order {order_id} is NOT eligible for return. "
            f"Delivered {days_since} days ago, which exceeds the 30-day return window "
            f"(delivery date: {delivery_date_str})."
        )

    days_remaining = return_window - days_since
    items_str = ", ".join(item["name"] for item in order["items"])
    return (
        f"Order {order_id} IS eligible for return. "
        f"{days_remaining} days remaining in the 30-day return window. "
        f"Items: {items_str}. Total: ${order['total_amount']:.2f}. "
        f"A $6.99 return label fee applies for change-of-mind returns."
    )


@tool
def get_tracking_status(order_id: str) -> str:
    """
    Get the shipping carrier and tracking number for an order.
    Use this when the customer asks specifically about where their package is.
    """
    db = get_orders_db()
    order = db.get(order_id.strip().upper())

    if not order:
        return f"Order '{order_id}' not found."

    if not order.get("tracking_number"):
        status = order["status"]
        if status == "processing":
            return f"Order {order_id} is still being processed and has not shipped yet."
        elif status == "cancelled":
            return f"Order {order_id} was cancelled and was never shipped."
        return f"No tracking information available for order {order_id}."

    return (
        f"Tracking for order {order_id}:\n"
        f"Carrier: {order['carrier']}\n"
        f"Tracking Number: {order['tracking_number']}\n"
        f"Status: {order['status'].upper().replace('_', ' ')}\n"
        + (f"Estimated Delivery: {order['estimated_delivery']}" if order.get("estimated_delivery") else "")
        + (f"Delivered On: {order['delivery_date']}" if order.get("delivery_date") else "")
    )


@tool
def get_recent_orders_for_customer(customer_email: str) -> str:
    """
    Look up recent orders for a customer by their email address.
    Returns the last 5 orders. Use this when the customer doesn't have their order ID.
    """
    db = get_orders_db()
    email = customer_email.strip().lower()
    matching = [
        o for o in db.values()
        if o.get("customer_email", "").lower() == email
    ]

    if not matching:
        return f"No orders found for email '{customer_email}'."

    # Sort by order_date descending
    matching.sort(key=lambda o: o["order_date"], reverse=True)
    recent = matching[:5]

    lines = [f"Found {len(matching)} order(s) for {customer_email}. Most recent:"]
    for o in recent:
        lines.append(
            f"  {o['order_id']} | {o['order_date']} | {o['status'].upper()} | ${o['total_amount']:.2f}"
        )
    return "\n".join(lines)


# All tools as a list for easy agent import
ORDER_TOOLS = [
    lookup_order_by_id,
    check_return_eligibility,
    get_tracking_status,
    get_recent_orders_for_customer,
]
