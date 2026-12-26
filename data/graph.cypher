// Idempotent knowledge graph seed for all products in data/seed.sql.
// Uses MERGE so re-running never creates duplicate nodes or relationships.

// Policies
MERGE (p_elec:Policy {name: "1-Year Limited Electronics Warranty"})
  SET p_elec.summary = "Covers manufacturing defects, faulty switches, and dead batteries for 1 year.";
MERGE (p_acc:Policy {name: "6-Month Accessories Warranty"})
  SET p_acc.summary = "Covers structural and material defects for 6 months.";
MERGE (p_ref:Policy {name: "7-Day Full Refund Policy"})
  SET p_ref.summary = "Full refunds only within 7 days of delivery with admin approval.";

// Products (matching data/seed.sql exactly)
MERGE (mouse:Product {name: "Wireless Mouse"})
MERGE (hub:Product {name: "USB-C Hub"})
MERGE (kb:Product {name: "Mechanical Keyboard"})
MERGE (sleeve:Product {name: "Laptop Sleeve"})
MERGE (hp:Product {name: "Noise-Cancelling Headphones"})
MERGE (stand:Product {name: "27-inch Monitor Stand"})

// Policy coverage
MERGE (mouse)-[:COVERED_BY]->(p_elec)
MERGE (mouse)-[:COVERED_BY]->(p_ref)
MERGE (hub)-[:COVERED_BY]->(p_elec)
MERGE (hub)-[:COVERED_BY]->(p_ref)
MERGE (kb)-[:COVERED_BY]->(p_elec)
MERGE (kb)-[:COVERED_BY]->(p_ref)
MERGE (hp)-[:COVERED_BY]->(p_elec)
MERGE (hp)-[:COVERED_BY]->(p_ref)
MERGE (sleeve)-[:COVERED_BY]->(p_acc)
MERGE (sleeve)-[:COVERED_BY]->(p_ref)
MERGE (stand)-[:COVERED_BY]->(p_acc)
MERGE (stand)-[:COVERED_BY]->(p_ref)

// Components, Issues, and Solutions
// Wireless Mouse
MERGE (c_wheel:Component {name: "Scroll Wheel"})
MERGE (c_rx:Component {name: "USB Receiver"})
MERGE (i_wheel:Issue {name: "Scroll wheel jumps or broken"})
MERGE (s_wheel:Solution {name: "Replace battery, reconnect USB receiver, and test on a flat surface"})
MERGE (mouse)-[:HAS_COMPONENT]->(c_wheel)
MERGE (mouse)-[:HAS_COMPONENT]->(c_rx)
MERGE (mouse)-[:HAS_ISSUE]->(i_wheel)
MERGE (i_wheel)-[:AFFECTS]->(c_wheel)
MERGE (i_wheel)-[:FIXED_BY]->(s_wheel)

// USB-C Hub
MERGE (c_hdmi:Component {name: "HDMI Port"})
MERGE (i_hub_disc:Issue {name: "Hub disconnects or no video output"})
MERGE (s_hub_disc:Solution {name: "Unplug all peripherals for 30 seconds and plug directly into the laptop port"})
MERGE (hub)-[:HAS_COMPONENT]->(c_hdmi)
MERGE (hub)-[:HAS_ISSUE]->(i_hub_disc)
MERGE (i_hub_disc)-[:AFFECTS]->(c_hdmi)
MERGE (i_hub_disc)-[:FIXED_BY]->(s_hub_disc)

// Mechanical Keyboard
MERGE (c_switch:Component {name: "Key Switch"})
MERGE (i_kb_stick:Issue {name: "Key sticks or double-registers"})
MERGE (s_kb_stick:Solution {name: "Remove keycap gently, blow compressed air around the switch, and re-seat"})
MERGE (kb)-[:HAS_COMPONENT]->(c_switch)
MERGE (kb)-[:HAS_ISSUE]->(i_kb_stick)
MERGE (i_kb_stick)-[:AFFECTS]->(c_switch)
MERGE (i_kb_stick)-[:FIXED_BY]->(s_kb_stick)

// Laptop Sleeve
MERGE (c_zip:Component {name: "Zipper"})
MERGE (i_zip:Issue {name: "Zipper snags"})
MERGE (s_zip:Solution {name: "Inspect for loose fabric threads and pull gently along the track"})
MERGE (sleeve)-[:HAS_COMPONENT]->(c_zip)
MERGE (sleeve)-[:HAS_ISSUE]->(i_zip)
MERGE (i_zip)-[:AFFECTS]->(c_zip)
MERGE (i_zip)-[:FIXED_BY]->(s_zip)

// Noise-Cancelling Headphones
MERGE (c_anc:Component {name: "ANC Microphone"})
MERGE (c_bt:Component {name: "Bluetooth Module"})
MERGE (i_anc:Issue {name: "Weak noise cancellation or Bluetooth drops"})
MERGE (s_anc:Solution {name: "Hold power button for 10 seconds to reset, re-pair, and charge to 100%"})
MERGE (hp)-[:HAS_COMPONENT]->(c_anc)
MERGE (hp)-[:HAS_COMPONENT]->(c_bt)
MERGE (hp)-[:HAS_ISSUE]->(i_anc)
MERGE (i_anc)-[:AFFECTS]->(c_anc)
MERGE (i_anc)-[:FIXED_BY]->(s_anc)

// 27-inch Monitor Stand
MERGE (c_clamp:Component {name: "Base Clamp"})
MERGE (i_wobble:Issue {name: "Stand wobbles or sinks"})
MERGE (s_wobble:Solution {name: "Tighten base clamp bolts with the included Allen key and check weight limit"})
MERGE (stand)-[:HAS_COMPONENT]->(c_clamp)
MERGE (stand)-[:HAS_ISSUE]->(i_wobble)
MERGE (i_wobble)-[:AFFECTS]->(c_clamp)
MERGE (i_wobble)-[:FIXED_BY]->(s_wobble);
