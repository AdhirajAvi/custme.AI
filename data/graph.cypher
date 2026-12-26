// Idempotent knowledge graph seed for all products in data/seed.sql.
// Each statement is standalone (no cross-statement variables) and uses MERGE.

// Policies
MERGE (p:Policy {name: "1-Year Limited Electronics Warranty"})
  SET p.summary = "Covers manufacturing defects, faulty switches, and dead batteries for 1 year.";

MERGE (p:Policy {name: "6-Month Accessories Warranty"})
  SET p.summary = "Covers structural and material defects for 6 months.";

MERGE (p:Policy {name: "7-Day Full Refund Policy"})
  SET p.summary = "Full refunds only within 7 days of delivery with admin approval.";

// Wireless Mouse
MERGE (prod:Product {name: "Wireless Mouse"})
MERGE (pol1:Policy {name: "1-Year Limited Electronics Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c1:Component {name: "Scroll Wheel"})
MERGE (c2:Component {name: "USB Receiver"})
MERGE (i:Issue {name: "Scroll wheel jumps or broken"})
MERGE (s:Solution {name: "Replace battery, reconnect USB receiver, and test on a flat surface"})
MERGE (i2:Issue {name: "Wireless Mouse won't connect"})
MERGE (s2:Solution {name: "Replace the battery, reconnect the USB receiver, and test on a flat non-reflective surface"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c1)
MERGE (prod)-[:HAS_COMPONENT]->(c2)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c1)
MERGE (i)-[:FIXED_BY]->(s)
MERGE (prod)-[:HAS_ISSUE]->(i2)
MERGE (i2)-[:AFFECTS]->(c2)
MERGE (i2)-[:FIXED_BY]->(s2);

// USB-C Hub
MERGE (prod:Product {name: "USB-C Hub"})
MERGE (pol1:Policy {name: "1-Year Limited Electronics Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c:Component {name: "HDMI Port"})
MERGE (i:Issue {name: "Hub disconnects or no video output"})
MERGE (s:Solution {name: "Unplug all peripherals for 30 seconds and plug directly into the laptop port"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c)
MERGE (i)-[:FIXED_BY]->(s);

// Mechanical Keyboard
MERGE (prod:Product {name: "Mechanical Keyboard"})
MERGE (pol1:Policy {name: "1-Year Limited Electronics Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c:Component {name: "Key Switch"})
MERGE (i:Issue {name: "Key sticks or double-registers"})
MERGE (s:Solution {name: "Remove keycap gently, blow compressed air around the switch, and re-seat"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c)
MERGE (i)-[:FIXED_BY]->(s);

// Laptop Sleeve
MERGE (prod:Product {name: "Laptop Sleeve"})
MERGE (pol1:Policy {name: "6-Month Accessories Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c:Component {name: "Zipper"})
MERGE (i:Issue {name: "Zipper snags"})
MERGE (s:Solution {name: "Inspect for loose fabric threads and pull gently along the track"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c)
MERGE (i)-[:FIXED_BY]->(s);

// Noise-Cancelling Headphones
MERGE (prod:Product {name: "Noise-Cancelling Headphones"})
MERGE (pol1:Policy {name: "1-Year Limited Electronics Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c1:Component {name: "ANC Microphone"})
MERGE (c2:Component {name: "Bluetooth Module"})
MERGE (i:Issue {name: "Weak noise cancellation or Bluetooth drops"})
MERGE (s:Solution {name: "Hold power button for 10 seconds to reset, re-pair, and charge to 100%"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c1)
MERGE (prod)-[:HAS_COMPONENT]->(c2)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c1)
MERGE (i)-[:FIXED_BY]->(s);

// 27-inch Monitor Stand
MERGE (prod:Product {name: "27-inch Monitor Stand"})
MERGE (pol1:Policy {name: "6-Month Accessories Warranty"})
MERGE (pol2:Policy {name: "7-Day Full Refund Policy"})
MERGE (c:Component {name: "Base Clamp"})
MERGE (i:Issue {name: "Stand wobbles or sinks"})
MERGE (s:Solution {name: "Tighten base clamp bolts with the included Allen key and check weight limit"})
MERGE (prod)-[:COVERED_BY]->(pol1)
MERGE (prod)-[:COVERED_BY]->(pol2)
MERGE (prod)-[:HAS_COMPONENT]->(c)
MERGE (prod)-[:HAS_ISSUE]->(i)
MERGE (i)-[:AFFECTS]->(c)
MERGE (i)-[:FIXED_BY]->(s);
