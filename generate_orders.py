"""
data/generate_orders.py
=======================
Generates 250 synthetic order records using Faker and saves them to orders.json.

Run:
    python data/generate_orders.py

Design decisions:
- We use Faker for realistic names/addresses so the mock API feels credible during the demo.
- Status distribution mirrors real e-commerce: most orders delivered, some in-transit, few edge cases.
- Each order has enough fields (items, timestamps, tracking, customer_id) for the Order Lookup
  agent to answer realistic customer questions.
"""

import json
import random
import sys
import os
from datetime import datetime, timedelta
from faker import Faker

# ── Config ───────────────────────────────────────────────────────────────────
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "orders.json")
NUM_ORDERS = 250
SEED = 42

fake = Faker()
random.seed(SEED)
Faker.seed(SEED)

# ── Product catalog (fictional store: "NovaMart") ────────────────────────────
PRODUCTS = [
    {"name": "NovaMart Wireless Earbuds Pro", "sku": "NM-WEP-001", "price": 79.99, "category": "Electronics"},
    {"name": "UltraView 4K Monitor 27\"", "sku": "NM-MON-002", "price": 349.99, "category": "Electronics"},
    {"name": "ErgoPeak Standing Desk", "sku": "NM-DSK-003", "price": 499.99, "category": "Furniture"},
    {"name": "CloudStep Running Shoes", "sku": "NM-SHO-004", "price": 129.99, "category": "Footwear"},
    {"name": "ArcLight Desk Lamp", "sku": "NM-LMP-005", "price": 45.99, "category": "Home"},
    {"name": "FrostKeep Insulated Bottle", "sku": "NM-BTL-006", "price": 34.99, "category": "Kitchen"},
    {"name": "SwiftCharge 65W GaN Charger", "sku": "NM-CHG-007", "price": 49.99, "category": "Electronics"},
    {"name": "MeshBreeze Office Chair", "sku": "NM-CHR-008", "price": 279.99, "category": "Furniture"},
    {"name": "ThermoPress Coffee Maker", "sku": "NM-COF-009", "price": 89.99, "category": "Kitchen"},
    {"name": "PixelSnap Webcam 1080p", "sku": "NM-CAM-010", "price": 69.99, "category": "Electronics"},
    {"name": "SoftGlow Night Light", "sku": "NM-NGL-011", "price": 22.99, "category": "Home"},
    {"name": "TrailBlazer Backpack 40L", "sku": "NM-BAG-012", "price": 119.99, "category": "Bags"},
    {"name": "ZenPad Drawing Tablet", "sku": "NM-TAB-013", "price": 199.99, "category": "Electronics"},
    {"name": "EcoWeave Yoga Mat", "sku": "NM-YGA-014", "price": 55.99, "category": "Sports"},
    {"name": "NovaMart Smart Plug (4-pack)", "sku": "NM-SPL-015", "price": 39.99, "category": "Electronics"},
]

# ── Status distribution ──────────────────────────────────────────────────────
# Weights: delivered(50%), in_transit(20%), processing(10%), delayed(8%), returned(7%), cancelled(5%)
STATUSES = ["delivered", "in_transit", "processing", "delayed", "returned", "cancelled"]
WEIGHTS  = [0.50,        0.20,         0.10,         0.08,      0.07,       0.05]

CARRIERS = ["FedEx", "UPS", "USPS", "DHL", "OnTrac"]

def random_date(start_days_ago: int, end_days_ago: int) -> datetime:
    delta = random.randint(end_days_ago, start_days_ago)
    return datetime.now() - timedelta(days=delta)

def make_order(order_index: int) -> dict:
    status = random.choices(STATUSES, weights=WEIGHTS, k=1)[0]

    # Pick 1-3 items
    num_items = random.randint(1, 3)
    items = []
    total = 0.0
    for _ in range(num_items):
        product = random.choice(PRODUCTS)
        qty = random.randint(1, 2)
        subtotal = round(product["price"] * qty, 2)
        total += subtotal
        items.append({
            "sku":      product["sku"],
            "name":     product["name"],
            "category": product["category"],
            "quantity": qty,
            "unit_price": product["price"],
            "subtotal": subtotal,
        })

    total = round(total, 2)
    order_date = random_date(90, 1)
    order_id = f"NM-{order_date.strftime('%Y%m')}-{10000 + order_index}"

    # Build status-specific fields
    tracking_number = None
    delivery_date   = None
    return_reason   = None
    return_status   = None
    cancellation_reason = None
    estimated_delivery  = None

    if status in ("delivered", "returned"):
        tracking_number  = fake.bothify("1Z###########")
        delivery_date    = (order_date + timedelta(days=random.randint(2, 7))).strftime("%Y-%m-%d")
        carrier          = random.choice(CARRIERS)
    elif status == "in_transit":
        tracking_number  = fake.bothify("1Z###########")
        carrier          = random.choice(CARRIERS)
        estimated_delivery = (order_date + timedelta(days=random.randint(1, 5))).strftime("%Y-%m-%d")
    elif status == "delayed":
        tracking_number  = fake.bothify("1Z###########")
        carrier          = random.choice(CARRIERS)
        estimated_delivery = (order_date + timedelta(days=random.randint(5, 14))).strftime("%Y-%m-%d")
    elif status == "cancelled":
        carrier = None
        cancellation_reason = random.choice([
            "Customer requested cancellation",
            "Item out of stock",
            "Payment verification failed",
            "Duplicate order",
        ])
    else:  # processing
        carrier = None
        estimated_delivery = (order_date + timedelta(days=random.randint(1, 3))).strftime("%Y-%m-%d")

    if status == "returned":
        return_reason = random.choice([
            "Item defective",
            "Wrong item received",
            "Changed mind",
            "Size/fit issue",
            "Item not as described",
        ])
        return_status = random.choice(["return_initiated", "in_transit_to_warehouse", "refund_processed"])

    return {
        "order_id":             order_id,
        "customer_id":          f"CUST-{fake.numerify('######')}",
        "customer_name":        fake.name(),
        "customer_email":       fake.email(),
        "order_date":           order_date.strftime("%Y-%m-%d"),
        "status":               status,
        "items":                items,
        "total_amount":         total,
        "currency":             "USD",
        "carrier":              carrier if "carrier" in dir() else None,
        "tracking_number":      tracking_number,
        "estimated_delivery":   estimated_delivery,
        "delivery_date":        delivery_date,
        "return_reason":        return_reason,
        "return_status":        return_status,
        "cancellation_reason":  cancellation_reason,
        "shipping_address": {
            "street":  fake.street_address(),
            "city":    fake.city(),
            "state":   fake.state_abbr(),
            "zip":     fake.zipcode(),
            "country": "US",
        },
    }


def main():
    print(f"Generating {NUM_ORDERS} synthetic orders...")
    orders = [make_order(i) for i in range(NUM_ORDERS)]
    with open(OUTPUT_PATH, "w") as f:
        json.dump(orders, f, indent=2)
    print(f"Saved {NUM_ORDERS} orders → {OUTPUT_PATH}")

    # Print status distribution summary
    from collections import Counter
    counts = Counter(o["status"] for o in orders)
    for status, count in sorted(counts.items()):
        print(f"  {status:20s}: {count}")


if __name__ == "__main__":
    main()
