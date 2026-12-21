from app.services import store as store_module
from app.services.store import DocumentStore


def test_documents_survive_a_restart(tmp_path):
    path = str(tmp_path / "notes.db")
    saved = DocumentStore(path).add("bio.pdf", [(3, "Enzymes lower the activation energy.")])

    reopened = DocumentStore(path)  # a new instance has an empty cache, like a new process
    doc = reopened.get(saved.id)
    assert (doc.filename, doc.text, doc.chunks) == ("bio.pdf", saved.text, saved.chunks)
    assert doc.index.search("What do enzymes do?")[0][0].page == 3
    assert [(d.id, d.chunk_count) for d in reopened.all()] == [(saved.id, 1)]


def test_delete_is_seen_by_other_instances(tmp_path):
    path = str(tmp_path / "notes.db")
    first, second = DocumentStore(path), DocumentStore(path)
    doc = first.add("a.txt", [(None, "Some notes")])
    assert second.get(doc.id) is not None
    assert first.delete(doc.id) is True
    assert second.get(doc.id) is None
    assert second.delete(doc.id) is False


def test_cache_is_bounded_but_old_documents_still_load(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "CACHE_SIZE", 2)
    store = DocumentStore(str(tmp_path / "notes.db"))
    ids = [store.add(f"{i}.txt", [(None, f"note number {i}")]).id for i in range(4)]
    assert len(store._cache) == 2
    assert store.get(ids[0]).text == "note number 0"
