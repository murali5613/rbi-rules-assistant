"""Configuration for the RBI Rules Assistant RAG system."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SHARED_RAW_DIR = PROJECT_ROOT.parents[1] / "data" / "rbi"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EVAL_DIR = PROJECT_ROOT / "eval"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Mapping of official downloaded RBI Master Directions HTML files
RBI_DOCUMENTS = [
    {
        "file": "kyc_directions_2016.html",
        "doc_id": "RBI_KYC_2016",
        "short_name": "KYC Master Direction (2016)",
        "title": "Reserve Bank of India (Know Your Customer (KYC)) Directions, 2016",
        "source_url": "https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=11566",
    },
    {
        "file": "prepaid_payment_instruments_2021.html",
        "doc_id": "RBI_PPI_2021",
        "short_name": "PPI Master Direction (2021)",
        "title": "Master Directions on Prepaid Payment Instruments (PPIs), 2021",
        "source_url": "https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=12156",
    },
    {
        "file": "outsourcing_it_services_2023.html",
        "doc_id": "RBI_IT_OUTSOURCING_2023",
        "short_name": "IT Outsourcing MD (2023)",
        "title": "Master Direction on Outsourcing of Information Technology Services, 2023",
        "source_url": "https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=12486",
    },
    {
        "file": "it_governance_risk_controls_2023.html",
        "doc_id": "RBI_IT_GOV_2023",
        "short_name": "IT Governance MD (2023)",
        "title": "Reserve Bank of India (IT Governance, Risk, Controls and Assurance Practices) Directions, 2023",
        "source_url": "https://rbi.org.in/Scripts/BS_ViewMasterDirections.aspx?id=12562",
    },
]

# Default retrieval & abstention settings (calibrated via eval/benchmark.py)
DEFAULT_CHUNK_SIZE = 550
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 5
DEFAULT_ABSTAIN_THRESHOLD = 0.40

MODEL_PRICING_PER_1M = {
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "offline-extractive": (0.00, 0.00),
}
