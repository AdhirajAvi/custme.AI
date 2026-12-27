import pytest

from app import memory as memory_module


@pytest.fixture(autouse=True)
def fake_memory(monkeypatch):
    """Prevent any test from calling real Mem0 or Gemini by default."""
    monkeypatch.setattr(memory_module, "search_memories", lambda *args, **kwargs: [])
    monkeypatch.setattr(memory_module, "add_memory", lambda *args, **kwargs: None)
