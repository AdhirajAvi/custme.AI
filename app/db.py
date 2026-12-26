import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "support.db"
SEED_PATH = BASE_DIR / "data" / "seed.sql"


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | str | None = None) -> None:
    seed_sql = SEED_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(seed_sql)


if __name__ == "__main__":
    init_db()
    with get_connection() as conn:
        tables = [
            "users",
            "orders",
            "order_items",
            "tickets",
            "refunds",
            "approvals",
        ]
        print(f"Initialized database at {DB_PATH}")
        for table in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table}: {count} rows")

        print("\nOrders:")
        rows = conn.execute(
            "SELECT id, user_id, status, total_amount, delivered_at FROM orders ORDER BY id"
        ).fetchall()
        for row in rows:
            print(dict(row))
