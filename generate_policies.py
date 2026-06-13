"""
data/generate_policies.py
=========================
Writes all NovaMart policy and FAQ documents to disk as plain-text files.
These are the ground-truth documents that will be indexed into ChromaDB.

We generate them here (instead of using a real retailer's docs) so that:
1. We own the ground truth — RAGAS evaluation is meaningful.
2. No ToS concerns with scraping real retailer data.
3. We can craft documents that exercise every agent pathway.

Run:
    python data/generate_policies.py
"""

import os

BASE = os.path.dirname(__file__)
POLICIES_DIR = os.path.join(BASE, "policies")
FAQ_DIR      = os.path.join(BASE, "faq")
os.makedirs(POLICIES_DIR, exist_ok=True)
os.makedirs(FAQ_DIR, exist_ok=True)


# ── 1. Shipping Policy ───────────────────────────────────────────────────────
SHIPPING_POLICY = """
NovaMart Shipping Policy
========================
Last updated: January 2025

1. SHIPPING DESTINATIONS
   NovaMart ships to all 50 US states and US territories. International shipping
   is currently unavailable.

2. PROCESSING TIME
   Orders placed before 2:00 PM Eastern Time (Monday–Friday, excluding holidays)
   are processed the same business day. Orders placed after 2:00 PM or on
   weekends/holidays are processed the next business day.

3. SHIPPING METHODS AND ESTIMATED DELIVERY TIMES

   Standard Shipping (Free on orders over $50):
   - Estimated delivery: 5–7 business days from ship date
   - Carriers: USPS, FedEx Ground, UPS Ground

   Expedited Shipping ($9.99):
   - Estimated delivery: 2–3 business days from ship date
   - Carriers: FedEx Express, UPS 2-Day

   Overnight Shipping ($24.99):
   - Estimated delivery: 1 business day from ship date (order must be placed
     before 12:00 PM Eastern Time)
   - Carriers: FedEx Priority Overnight, UPS Next Day Air

4. SHIPPING COST FOR ORDERS UNDER $50
   Standard shipping costs $5.99 for orders under $50.

5. TRACKING
   A tracking number is emailed to the address on file within 24 hours of
   shipment. Tracking information may take up to 12 hours to update in the
   carrier's system after the initial scan.

6. DELAYED SHIPMENTS
   NovaMart is not responsible for carrier delays due to weather, natural
   disasters, or other force majeure events. If your order is delayed beyond
   the estimated window by more than 3 business days, please contact our
   support team and we will investigate with the carrier.

7. LOST PACKAGES
   If your tracking shows "delivered" but you have not received the package:
   a. Check with neighbors and in all common areas of your address.
   b. Wait 24 hours — carriers occasionally mark packages as delivered early.
   c. Contact the carrier directly with your tracking number.
   d. If unresolved after 48 hours, contact NovaMart Support with your order
      ID. We will file a carrier claim. Resolution typically takes 5–10 business
      days. NovaMart will reship or refund verified lost packages.

8. INCORRECT ADDRESS
   If an order is shipped to an address provided incorrectly by the customer,
   NovaMart is not liable for non-delivery. The customer may be charged a
   re-shipping fee.

9. PO BOXES AND APO/FPO
   We ship to PO Boxes and APO/FPO addresses via USPS Priority Mail.
   Expedited and Overnight options are not available for these addresses.
"""

# ── 2. Returns & Refunds Policy ──────────────────────────────────────────────
RETURNS_POLICY = """
NovaMart Returns and Refunds Policy
=====================================
Last updated: January 2025

1. RETURN WINDOW
   Most items may be returned within 30 days of the delivery date for a full
   refund or exchange, provided they meet the conditions below.

   Extended Holiday Return Window: Items purchased between November 15 and
   December 31 may be returned until January 31 of the following year.

2. RETURN CONDITIONS
   To be eligible for a return, the item must be:
   - In original, unused, or lightly-used condition
   - In original packaging with all accessories, manuals, and tags included
   - Accompanied by the original order confirmation or packing slip

3. NON-RETURNABLE ITEMS
   The following items cannot be returned:
   - Items marked "Final Sale" at time of purchase
   - Personalized or custom-engraved items
   - Downloadable software or digital products
   - Items with missing serial numbers or tampered security seals
   - Hygiene products that have been opened (earbuds, headphones without
     original seal)

4. HOW TO INITIATE A RETURN
   a. Log in to your NovaMart account and navigate to "My Orders."
   b. Select the order and the item(s) you wish to return.
   c. Choose a return reason and select "Refund" or "Exchange."
   d. Print the prepaid return shipping label (provided at no charge for
      defective/wrong items; $6.99 label fee for change-of-mind returns).
   e. Drop the package off at any FedEx or USPS location within 7 days of
      initiating the return.

5. RETURN SHIPPING COSTS
   - Defective or incorrect item received: NovaMart covers return shipping.
   - Change of mind / no longer needed: $6.99 label fee deducted from refund.

6. REFUND PROCESSING
   Once the returned item is received and inspected at our warehouse (1–3
   business days after carrier delivery), refunds are issued within:
   - Original payment method (credit/debit card): 3–5 business days to appear
   - NovaMart store credit: immediately upon inspection approval

7. PARTIAL REFUNDS
   A partial refund may be issued if:
   - The item is returned in a condition different from what was received
   - Accessories or parts are missing from the return
   - The item shows excessive wear beyond normal use

8. REFUND THRESHOLDS AND ESCALATION
   - Refunds up to $100 are approved automatically by our support system for
     eligible returns.
   - Refunds between $100 and $500 require supervisor review (handled within
     1 business day).
   - Refunds above $500 require senior management approval (2–3 business days).
   Support agents may NOT promise or authorize refunds above $100 without
   escalation to a supervisor.

9. DAMAGED ITEMS
   If an item arrives damaged, contact support within 48 hours of delivery with:
   - Your order ID
   - Photos of the damaged item and packaging
   We will ship a replacement or issue a full refund, including original
   shipping charges, at no additional cost.

10. EXCHANGES
    Exchanges are subject to product availability. If the desired exchange item
    is unavailable, a refund will be issued instead.

11. STORE CREDIT
    Store credit never expires and can be used on any NovaMart purchase. It
    cannot be transferred, combined with other promotions beyond standard rules,
    or redeemed for cash.
"""

# ── 3. Warranty Policy ───────────────────────────────────────────────────────
WARRANTY_POLICY = """
NovaMart Warranty Policy
=========================
Last updated: January 2025

1. NOVAMART LIMITED WARRANTY
   NovaMart warrants that products sold on NovaMart.com will be free from
   material defects in workmanship and materials under normal use for a period
   of one (1) year from the original date of purchase.

2. WHAT IS COVERED
   - Manufacturing defects
   - Failure of product components under normal use
   - Hardware malfunctions not caused by user damage

3. WHAT IS NOT COVERED
   - Physical damage caused by accident, misuse, or abuse
   - Cosmetic damage (scratches, dents) that do not affect functionality
   - Damage caused by unauthorized modifications or repairs
   - Normal wear and tear
   - Consumable components (batteries, filters, bulbs) unless failure is due
     to a manufacturing defect within 90 days of purchase

4. HOW TO MAKE A WARRANTY CLAIM
   Contact NovaMart Support with:
   - Your order ID or proof of purchase
   - A description of the defect
   - Photos or video demonstrating the issue (where applicable)
   Our team will review your claim within 2 business days.

5. WARRANTY REMEDY
   At NovaMart's discretion, warranty claims will be resolved by:
   - Repair or replacement of the defective product
   - Issuance of store credit equal to the purchase price

6. MANUFACTURER WARRANTIES
   Some products sold on NovaMart carry additional manufacturer warranties.
   These are separate from the NovaMart Limited Warranty and must be claimed
   directly with the manufacturer.
"""

# ── 4. FAQ Document ──────────────────────────────────────────────────────────
FAQ_DOC = """
NovaMart Frequently Asked Questions
=====================================

ACCOUNT & ORDERS
-----------------

Q: How do I track my order?
A: Log in to your NovaMart account and go to "My Orders." Click on the order
   to see its current status and tracking information. You can also use the
   tracking number emailed to you to track directly on the carrier's website.

Q: Can I modify or cancel my order after placing it?
A: Orders can be modified or cancelled within 1 hour of placement. After that,
   the order enters our fulfillment system and cannot be changed. Contact
   support immediately if you need to cancel — we will try our best, but
   cannot guarantee cancellation once processing begins.

Q: I placed an order but didn't receive a confirmation email. What should I do?
A: Check your spam/junk folder first. If the email is not there, verify that
   the email address on your account is correct. You can also find your order
   under "My Orders" in your account. If the order does not appear, contact
   support — the charge may not have gone through correctly.

Q: Can I change my shipping address after placing an order?
A: Address changes are possible within 1 hour of placement, before fulfillment
   begins. Contact support immediately. We cannot guarantee address changes
   once the order is in processing.

PAYMENTS & PRICING
-------------------

Q: What payment methods does NovaMart accept?
A: We accept Visa, Mastercard, American Express, Discover, PayPal, Apple Pay,
   Google Pay, and NovaMart store credit. We do not accept cash, checks, or
   wire transfers.

Q: Why was my card charged twice?
A: This is typically a temporary authorization hold, not a duplicate charge.
   Authorization holds release within 3–5 business days. If you see two
   completed charges (not pending), contact support with your order ID and
   bank statement screenshot.

Q: Does NovaMart price match?
A: Yes. If you find the identical item (same SKU, sold and shipped by NovaMart)
   at a lower price on Amazon, Best Buy, or Target within 14 days of purchase,
   we will match the price. Contact support with a link to the competitor's
   listing. Price matching excludes clearance, open-box, and third-party
   seller prices.

PRODUCTS
---------

Q: Are NovaMart Wireless Earbuds Pro compatible with Android and iOS?
A: Yes. The NovaMart Wireless Earbuds Pro use Bluetooth 5.3 and are compatible
   with any Bluetooth-enabled device, including Android phones, iPhones, iPads,
   Macs, and Windows PCs.

Q: What is the battery life of the NovaMart Wireless Earbuds Pro?
A: The earbuds provide up to 8 hours of playback per charge. The charging case
   provides an additional 24 hours, giving 32 hours total. A 15-minute quick
   charge provides 2 hours of playback.

Q: Does the UltraView 4K Monitor support HDR?
A: Yes. The UltraView 4K Monitor 27" supports HDR400 and covers 95% of the
   DCI-P3 color gamut. It includes one HDMI 2.1 port, one DisplayPort 1.4,
   and two USB-A 3.0 ports.

Q: Is the ErgoPeak Standing Desk motorized?
A: Yes. The ErgoPeak Standing Desk has a dual-motor electric lift system with
   height range 24"–50". It includes three programmable memory presets and
   an anti-collision safety system.

Q: What is the weight capacity of the MeshBreeze Office Chair?
A: The MeshBreeze Office Chair supports up to 300 lbs. It features adjustable
   lumbar support, 4D armrests, and a recline range of 100°–135°.

Q: How long does the FrostKeep Insulated Bottle keep drinks cold?
A: The FrostKeep Insulated Bottle keeps beverages cold for up to 24 hours and
   hot for up to 12 hours. It is made from 18/8 food-grade stainless steel
   and is BPA-free.

SHIPPING
---------
Q: How long does standard shipping take?
A: Standard shipping takes 5–7 business days from the ship date. Orders over
   $50 qualify for free standard shipping.

Q: Do you offer same-day delivery?
A: Same-day delivery is not currently available. Our fastest option is
   Overnight Shipping ($24.99) for orders placed before 12:00 PM Eastern Time.

Q: My package says delivered but I didn't receive it.
A: Check with neighbors and in all common areas of your building. Wait 24 hours
   — carriers sometimes mark packages as delivered slightly early. If still
   missing after 48 hours, contact NovaMart Support with your order ID.

RETURNS
--------
Q: How do I return an item?
A: Log in, go to "My Orders," select the item, and click "Return." Print the
   prepaid label and drop off at FedEx or USPS within 7 days.

Q: How long does a refund take?
A: Once we receive the returned item, refunds are processed within 1–3 business
   days. Credit card refunds take an additional 3–5 business days to appear.

Q: Can I return an opened item?
A: Most opened items can be returned within 30 days if they are in lightly-used
   condition with original packaging. Exceptions include hygiene products and
   items marked Final Sale.
"""

# ── 5. Product Catalog ───────────────────────────────────────────────────────
PRODUCT_CATALOG = """
NovaMart Product Catalog — Selected Items
==========================================

1. NovaMart Wireless Earbuds Pro | SKU: NM-WEP-001 | $79.99
   Category: Electronics
   Description: True wireless earbuds with active noise cancellation,
   Bluetooth 5.3, 8-hour battery + 24-hour charging case. IPX5 water
   resistance. Touch controls. Compatible with iOS, Android, Windows, Mac.
   Dimensions: 22mm x 18mm (each earbud). Case: 60mm x 45mm x 30mm.
   Weight: 5.4g per earbud. Colors: Midnight Black, Pearl White, Sky Blue.

2. UltraView 4K Monitor 27" | SKU: NM-MON-002 | $349.99
   Category: Electronics
   Description: 27-inch IPS 4K (3840x2160) monitor, 144Hz refresh rate,
   HDR400, 95% DCI-P3 color gamut, 1ms response time (MPRT). Ports: HDMI
   2.1, DisplayPort 1.4, 2x USB-A 3.0. Built-in KVM switch. Height, tilt,
   and swivel adjustable stand. VESA 100x100mm compatible.

3. ErgoPeak Standing Desk | SKU: NM-DSK-003 | $499.99
   Category: Furniture
   Description: Electric height-adjustable desk, range 24"–50", dual-motor
   system, anti-collision technology, 3 programmable presets. Desktop
   dimensions: 60" x 30". Load capacity: 350 lbs. Cable management tray
   included. Frame color: Silver or Black. Desktop: Walnut or White Matte.

4. CloudStep Running Shoes | SKU: NM-SHO-004 | $129.99
   Category: Footwear
   Description: Lightweight neutral running shoe with CloudFoam midsole,
   responsive cushioning, breathable mesh upper. Available in Men's sizes
   7–14 (including half sizes) and Women's sizes 5–12. Drop: 8mm.
   Weight: 9.5oz (M10). Colors: Volt/Black, Arctic Grey, Coral/White.

5. ArcLight Desk Lamp | SKU: NM-LMP-005 | $45.99
   Category: Home
   Description: LED desk lamp with 5 brightness levels, 3 color temperatures
   (warm/natural/cool), USB-A charging port, memory function. Articulating
   arm extends to 24 inches. Energy consumption: 12W. CRI 90+.

6. FrostKeep Insulated Bottle | SKU: NM-BTL-006 | $34.99
   Category: Kitchen
   Description: 32oz vacuum-insulated stainless steel water bottle. Keeps
   cold 24 hours, hot 12 hours. BPA-free. Wide mouth with leak-proof lid.
   Dishwasher safe (lid hand-wash only). Colors: Slate, Sage, Terracotta,
   Ink Blue.

7. SwiftCharge 65W GaN Charger | SKU: NM-CHG-007 | $49.99
   Category: Electronics
   Description: 65W GaN (Gallium Nitride) wall charger, 3-port (2x USB-C
   PD, 1x USB-A). Charges a MacBook Pro in ~1.5 hours. Foldable US prongs.
   Compact: 1.7" x 1.7" x 1.2". Compatible with all USB-PD and Quick Charge
   devices. Smart power distribution adjusts to connected devices.

8. MeshBreeze Office Chair | SKU: NM-CHR-008 | $279.99
   Category: Furniture
   Description: Full-mesh ergonomic office chair. Weight capacity: 300 lbs.
   Adjustable: seat height, lumbar support, 4D armrests, headrest. Recline
   range 100°–135° with tension control. Seat dimensions: 20" x 18.5".
   Back height: 23". Matte black aluminum base with PU casters.

9. ThermoPress Coffee Maker | SKU: NM-COF-009 | $89.99
   Category: Kitchen
   Description: 12-cup drip coffee maker with stainless steel thermal carafe
   (no warming plate needed). Programmable 24-hour timer. Brew strength
   selector (regular/bold). Pause-and-pour feature. Self-cleaning cycle.
   Water filter included.

10. PixelSnap Webcam 1080p | SKU: NM-CAM-010 | $69.99
    Category: Electronics
    Description: 1080p/30fps USB webcam with auto-focus, built-in noise-
    cancelling stereo microphones, 90-degree field of view. Works with Zoom,
    Teams, Google Meet. Plug-and-play (no driver needed). Privacy cover
    included. Clip mount fits monitors 0.4"–1.3" thick.

11. ZenPad Drawing Tablet | SKU: NM-TAB-013 | $199.99
    Category: Electronics
    Description: 10x6.25 inch active area drawing tablet, 8192 pressure
    levels, ±60° tilt recognition, 5080 LPI resolution, 266 PPS report
    rate. Battery-free stylus. Compatible with Windows 10+, macOS 10.14+,
    Linux. Works with Photoshop, Illustrator, Clip Studio Paint, Krita.

12. EcoWeave Yoga Mat | SKU: NM-YGA-014 | $55.99
    Category: Sports
    Description: 6mm thick natural rubber yoga mat with moisture-wicking
    microfiber top layer. Dimensions: 72" x 24". Non-slip bottom. Includes
    carrying strap. Machine washable. Free of PVC, phthalates, and heavy
    metals. Weight: 5.2 lbs. Colors: Sunrise, Forest, Ocean, Sand.
"""

# ── Write all files ──────────────────────────────────────────────────────────
FILES = {
    os.path.join(POLICIES_DIR, "shipping_policy.txt"):  SHIPPING_POLICY,
    os.path.join(POLICIES_DIR, "returns_policy.txt"):   RETURNS_POLICY,
    os.path.join(POLICIES_DIR, "warranty_policy.txt"):  WARRANTY_POLICY,
    os.path.join(FAQ_DIR,      "faq.txt"):               FAQ_DOC,
    os.path.join(FAQ_DIR,      "product_catalog.txt"):   PRODUCT_CATALOG,
}

def main():
    for path, content in FILES.items():
        with open(path, "w") as f:
            f.write(content.strip())
        print(f"Written: {path}")
    print("All policy and FAQ documents generated.")

if __name__ == "__main__":
    main()
