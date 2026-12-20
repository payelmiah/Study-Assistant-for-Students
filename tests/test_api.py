def upload(client, text, name="notes.txt"):
    resp = client.post("/documents", files={"file": (name, text.encode(), "text/plain")})
    assert resp.status_code == 201, resp.text
    return resp.json()["doc_id"]


def test_root_and_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").json()["llm_mode"] == "offline"


def test_upload_list_delete(client, notes):
    doc_id = upload(client, notes)
    assert [d["doc_id"] for d in client.get("/documents").json()] == [doc_id]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_upload_rejects_unsupported_and_empty_files(client):
    bad = client.post("/documents", files={"file": ("a.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 415
    empty = client.post("/documents", files={"file": ("a.txt", b"   ", "text/plain")})
    assert empty.status_code == 422


def test_ask_offline_returns_best_passage_with_sources(client, notes):
    doc_id = upload(client, notes)
    body = client.post("/ask", json={"doc_id": doc_id, "question": "What do enzymes do?"}).json()
    assert body["mode"] == "offline"
    assert "enzymes" in body["answer"].lower()
    assert body["sources"][0]["ref"] == 1


def test_ask_unknown_document(client):
    assert client.post("/ask", json={"doc_id": "nope", "question": "Anything?"}).status_code == 404


def test_ask_with_llm_cites_sources(client, notes, fake_llm):
    doc_id = upload(client, notes)
    body = client.post("/ask", json={"doc_id": doc_id, "question": "Where is glucose made?"}).json()
    assert body["mode"] == "llm"
    assert "[1]" in body["answer"]
    assert "EXCERPTS" in fake_llm.calls[-1] and "glucose" in fake_llm.calls[-1].lower()


def test_offline_study_material(client, notes):
    summary = client.post("/generate_summary/", json={"content": notes}).json()
    assert summary["mode"] == "offline" and len(summary["summary"]) > 50

    mcqs = client.post("/generate_mcqs/", json={"content": notes, "n": 3}).json()["mcqs"]
    assert 1 <= len(mcqs) <= 3
    for q in mcqs:
        assert len(q["options"]) == 4 and q["answer"] in q["options"]
        assert "_____" in q["question"]

    exam = client.post("/generate_exam_questions/", json={"content": notes, "n": 4}).json()
    assert len(exam["exam_questions"]) == 4


def test_study_material_from_uploaded_doc(client, notes):
    doc_id = upload(client, notes)
    resp = client.post("/generate_summary/", json={"doc_id": doc_id})
    assert resp.status_code == 200


def test_llm_mcqs_drop_invalid_items(client, notes, fake_llm):
    body = client.post("/generate_mcqs/", json={"content": notes, "n": 5}).json()
    assert body["mode"] == "llm"
    assert [q["answer"] for q in body["mcqs"]] == ["Stroma"]


def test_request_validation(client):
    assert client.post("/generate_summary/", json={}).status_code == 422
    assert client.post("/generate_mcqs/", json={"content": "x", "n": 50}).status_code == 422
