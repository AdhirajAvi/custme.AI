PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    total_amount REAL NOT NULL,
    created_at TEXT NOT NULL,
    delivered_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users (id)
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    product_name TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders (id)
);

CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_call_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    order_id TEXT,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id),
    FOREIGN KEY (order_id) REFERENCES orders (id)
);

CREATE TABLE IF NOT EXISTS refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_call_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'approved',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id),
    FOREIGN KEY (order_id) REFERENCES orders (id)
);

CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    tool_call_id TEXT,
    user_id TEXT NOT NULL,
    action TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    decision_note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    decided_at TEXT,
    FOREIGN KEY (user_id) REFERENCES users (id)
);

-- Demo users
INSERT OR IGNORE INTO users (id, name, email) VALUES
    ('u1', 'Alice Patel', 'alice@example.com'),
    ('u2', 'Bob Smith', 'bob@example.com');

-- Orders with dates relative to today so tests never expire
INSERT OR IGNORE INTO orders (id, user_id, status, total_amount, created_at, delivered_at) VALUES
    ('ORD-1001', 'u1', 'delivered',  79.99,  date('now', '-8 days'),  date('now', '-3 days')),
    ('ORD-1002', 'u1', 'delivered',  249.50, date('now', '-7 days'),  date('now', '-2 days')),
    ('ORD-1003', 'u1', 'in_transit', 45.00,  date('now', '-3 days'),  NULL),
    ('ORD-1004', 'u2', 'delivered',  120.00, date('now', '-10 days'), date('now', '-5 days')),
    ('ORD-1005', 'u1', 'delivered',  199.00, date('now', '-46 days'), date('now', '-40 days'));

-- Order items (only insert if table is empty so re-running seed is idempotent)
INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1001', 'Wireless Mouse', 1, 29.99
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1001' AND product_name = 'Wireless Mouse');

INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1001', 'USB-C Hub', 1, 50.00
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1001' AND product_name = 'USB-C Hub');

INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1002', 'Mechanical Keyboard', 1, 249.50
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1002' AND product_name = 'Mechanical Keyboard');

INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1003', 'Laptop Sleeve', 1, 45.00
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1003' AND product_name = 'Laptop Sleeve');

INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1004', 'Noise-Cancelling Headphones', 1, 120.00
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1004' AND product_name = 'Noise-Cancelling Headphones');

INSERT INTO order_items (order_id, product_name, quantity, unit_price)
SELECT 'ORD-1005', '27-inch Monitor Stand', 1, 199.00
WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = 'ORD-1005' AND product_name = '27-inch Monitor Stand');
