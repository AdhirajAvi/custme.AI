from pathlib import Path

from app.config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

BASE_DIR = Path(__file__).resolve().parent.parent
CYPHER_PATH = BASE_DIR / "data" / "graph.cypher"

QUERY_PRODUCT_CYPHER = """
MATCH (p:Product)
WHERE toLower(p.name) CONTAINS toLower($product)
OPTIONAL MATCH (p)-[:HAS_COMPONENT]->(c:Component)
OPTIONAL MATCH (p)-[:COVERED_BY]->(pol:Policy)
OPTIONAL MATCH (p)-[:HAS_ISSUE]->(i:Issue)
WHERE $symptom IS NULL
   OR toLower(i.name) CONTAINS toLower($symptom)
   OR toLower(coalesce(c.name, '')) CONTAINS toLower($symptom)
OPTIONAL MATCH (i)-[:AFFECTS]->(ac:Component)
OPTIONAL MATCH (i)-[:FIXED_BY]->(s:Solution)
RETURN
    p.name AS product,
    collect(DISTINCT c.name) AS components,
    collect(DISTINCT pol.name) AS policies,
    collect(DISTINCT {
        issue: i.name,
        component: ac.name,
        solution: s.name
    }) AS issues
"""


def _make_driver():
    from neo4j import GraphDatabase

    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def query_graph_raw(
    product: str,
    symptom: str | None = None,
    driver=None,
) -> dict:
    """Run a fixed parameterized Cypher query against Neo4j."""
    owns_driver = driver is None
    active_driver = None
    try:
        active_driver = driver if driver is not None else _make_driver()
        cleaned_symptom = symptom.strip() if symptom and symptom.strip() else None
        params = {"product": product.strip(), "symptom": cleaned_symptom}
        with active_driver.session() as session:
            records = list(session.run(QUERY_PRODUCT_CYPHER, params))

        results = []
        for record in records:
            raw_issues = record["issues"] or []
            issues = [item for item in raw_issues if item.get("issue")]
            results.append(
                {
                    "product": record["product"],
                    "components": [c for c in (record["components"] or []) if c],
                    "policies": [p for p in (record["policies"] or []) if p],
                    "issues": issues,
                }
            )
        return {"results": results}
    except Exception as exc:
        return {"error": f"Knowledge graph service unavailable: {exc}"}
    finally:
        if owns_driver and active_driver is not None:
            active_driver.close()


def split_cypher_statements(script: str) -> list[str]:
    """Split a Cypher script into individual statements.

    Ignores single-line // comments and does not split on semicolons inside
    single- or double-quoted strings.
    """
    statements: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    i = 0
    n = len(script)

    while i < n:
        ch = script[i]
        if in_quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                buf.append(script[i + 1])
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch == "/" and i + 1 < n and script[i + 1] == "/":
            while i < n and script[i] != "\n":
                i += 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            buf.append(ch)
            i += 1
            continue

        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf.clear()
            i += 1
            continue

        buf.append(ch)
        i += 1

    trailing = "".join(buf).strip()
    if trailing:
        statements.append(trailing)
    return statements


def load_graph(cypher_path: Path | None = None, driver=None) -> int:
    path = cypher_path if cypher_path is not None else CYPHER_PATH
    script = path.read_text(encoding="utf-8")
    statements = split_cypher_statements(script)
    owns_driver = driver is None
    active_driver = driver if driver is not None else _make_driver()
    try:
        with active_driver.session() as session:
            for stmt in statements:
                session.run(stmt)
    finally:
        if owns_driver:
            active_driver.close()
    return len(statements)


if __name__ == "__main__":
    count = load_graph()
    print(f"Loaded {count} Cypher statements from {CYPHER_PATH}")
