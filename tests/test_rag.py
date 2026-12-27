"""Tests for hybrid retrieval, citations, abstention, and FastAPI endpoint."""

from fastapi.testclient import TestClient

from rbi_rag import api
from rbi_rag.ingest import RegulatoryChunk
from rbi_rag.pipeline import RBIRulesAssistant


def _sample_chunks() -> list[RegulatoryChunk]:
    return [
        RegulatoryChunk(
            chunk_id="KYC::P1::1",
            doc_id="RBI_KYC_2016",
            short_name="KYC MD (2016, archived)",
            doc_title="Reserve Bank of India (KYC) Directions, 2016 [REPEALED 28 Nov 2025]",
            paragraph_num="block-83",
            is_official_num=False,
            chunk_index=1,
            char_len=160,
            text="Video based Customer Identification Process (V-CIP) is an alternate method of customer identification with facial recognition by an authorised official.",
            source_url="https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=11566",
        ),
        RegulatoryChunk(
            chunk_id="KYC::P2::2",
            doc_id="RBI_KYC_2016",
            short_name="KYC MD (2016, archived)",
            doc_title="Reserve Bank of India (KYC) Directions, 2016 [REPEALED 28 Nov 2025]",
            paragraph_num="block-296",
            is_official_num=False,
            chunk_index=2,
            char_len=150,
            text="Regulated entities shall maintain all necessary records of domestic and international transactions for at least five years from the date of transaction.",
            source_url="https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=11566",
        ),
        RegulatoryChunk(
            chunk_id="PPI::P3::3",
            doc_id="RBI_PPI_2021",
            short_name="PPI Master Direction (2021)",
            doc_title="Master Directions on Prepaid Payment Instruments, 2021",
            paragraph_num="5.11",
            is_official_num=True,
            chunk_index=3,
            char_len=130,
            text="A cooling period of one year applies to rejected prepaid payment instrument authorisation applications to encourage serious applicants.",
            source_url="https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=12156",
        ),
        RegulatoryChunk(
            chunk_id="ITG::P4::4",
            doc_id="RBI_IT_GOV_2023",
            short_name="IT Governance MD (2023)",
            doc_title="RBI IT Governance Directions, 2023",
            paragraph_num="block-91",
            is_official_num=False,
            chunk_index=4,
            char_len=130,
            text="An Information Security Committee with the Chief Information Security Officer (CISO) shall operate under the oversight of ITSC.",
            source_url="https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=12562",
        ),
    ]


def test_retrieval_and_citation():
    assistant = RBIRulesAssistant(chunks=_sample_chunks(), provider="offline")
    resp = assistant.query("How long must transaction records be retained?", top_k=2)
    assert resp.abstained is False
    assert "five years" in resp.answer.lower()
    assert resp.citations[0]["paragraph_num"] == "block-296"


def test_out_of_scope_abstains():
    assistant = RBIRulesAssistant(chunks=_sample_chunks(), provider="offline")
    resp = assistant.query("What is the recipe for Hyderabadi chicken biryani?")
    assert resp.abstained is True
    assert resp.citations == []


def test_fastapi_endpoints(monkeypatch):
    assistant = RBIRulesAssistant(chunks=_sample_chunks(), provider="offline")
    monkeypatch.setattr(api, "get_assistant", lambda: assistant)
    client = TestClient(api.app)

    assert client.get("/health").status_code == 200
    r = client.post("/query", json={"question": "What is V-CIP?", "top_k": 2})
    assert r.status_code == 200
    assert r.json()["abstained"] is False
    assert len(r.json()["citations"]) == 2

    r_bad = client.post("/query", json={"question": "hi"})
    assert r_bad.status_code == 422
