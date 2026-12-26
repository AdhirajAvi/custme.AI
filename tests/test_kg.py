from app import kg, tools


class FakeSession:
    def __init__(self, records):
        self.records = records
        self.last_query = None
        self.last_params = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, params=None):
        self.last_query = query
        self.last_params = params
        return self.records


class FakeDriver:
    def __init__(self, records):
        self.session_obj = FakeSession(records)

    def session(self):
        return self.session_obj

    def close(self):
        pass


class BrokenDriver:
    def session(self):
        raise ConnectionError("Neo4j refused connection")

    def close(self):
        pass


def test_query_graph_product_only():
    driver = FakeDriver(
        [
            {
                "product": "Wireless Mouse",
                "components": ["Scroll Wheel", "USB Receiver"],
                "policies": ["1-Year Limited Electronics Warranty"],
                "issues": [
                    {
                        "issue": "Scroll wheel jumps or broken",
                        "component": "Scroll Wheel",
                        "solution": "Replace battery, reconnect USB receiver, and test on a flat surface",
                    }
                ],
            }
        ]
    )

    result = kg.query_graph_raw("Wireless Mouse", driver=driver)

    assert "results" in result
    assert len(result["results"]) == 1
    assert result["results"][0]["product"] == "Wireless Mouse"
    assert "Scroll Wheel" in result["results"][0]["components"]
    assert driver.session_obj.last_params == {"product": "Wireless Mouse", "symptom": None}
    assert "$product" in driver.session_obj.last_query
    assert "$symptom" in driver.session_obj.last_query


def test_query_graph_with_symptom_parameterized():
    driver = FakeDriver([])
    result = kg.query_graph_raw("Mechanical Keyboard", symptom="sticks", driver=driver)

    assert result == {"results": []}
    assert driver.session_obj.last_params == {
        "product": "Mechanical Keyboard",
        "symptom": "sticks",
    }


def test_query_graph_handles_service_down():
    result = kg.query_graph_raw("USB-C Hub", driver=BrokenDriver())
    assert "error" in result
    assert "unavailable" in result["error"].lower()


def test_query_graph_tool_and_schema():
    names = [t.name for t in tools.TOOLS]
    assert "query_graph" in names
    schema_props = list(tools.query_graph.tool_call_schema.model_json_schema()["properties"].keys())
    assert schema_props == ["product", "symptom"]


def test_split_cypher_handles_comments_and_strings():
    script = """
    // comment with ; semicolon
    MERGE (a:Policy {name: "One; Two"});
    MERGE (b:Policy {name: 'Three; Four'}); // trailing comment
    """
    stmts = kg.split_cypher_statements(script)
    assert len(stmts) == 2
    assert stmts[0] == 'MERGE (a:Policy {name: "One; Two"})'
    assert stmts[1] == "MERGE (b:Policy {name: 'Three; Four'})"


def test_load_graph_runs_each_statement_separately(tmp_path):
    executed = []

    class RecordingSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def run(self, query, params=None):
            executed.append(query)
            return []

    class RecordingDriver:
        def session(self):
            return RecordingSession()

        def close(self):
            pass

    cypher_file = tmp_path / "sample.cypher"
    cypher_file.write_text(
        '// header; comment\nMERGE (a:X {name: "A;1"});\nMERGE (b:Y {name: "B"});\n',
        encoding="utf-8",
    )

    count = kg.load_graph(cypher_path=cypher_file, driver=RecordingDriver())
    assert count == 2
    assert len(executed) == 2
    assert all(";" not in s.replace("A;1", "") for s in executed)
