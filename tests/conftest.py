"""Shared fixtures for tests under the repository's `tests` tree."""

import os
import sys
import tempfile
import pytest


# Add project root and src/ to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Pilot inputs live under their workspace, matching production data isolation.
YARROWIA_DATA_DIR = os.path.join(DATA_DIR, "yarrowia")
PROTEOMICS = os.path.join(YARROWIA_DATA_DIR, "proteomics", "PPI_yarrowia_protein_abundance_wAnnotations.csv")
LIPIDOMICS = os.path.join(YARROWIA_DATA_DIR, "lipidomics", "Lipidomics_process_csv.csv")
METABOLOMICS = os.path.join(YARROWIA_DATA_DIR, "metabolomics", "YLIP_Metabolomics_ALL_Modes_Pmart_normalized.xlsx")
SAMPLE_LINKS = os.path.join(YARROWIA_DATA_DIR, "sample_links_info.csv")

HAS_REAL_DATA = os.path.exists(PROTEOMICS) and os.path.exists(LIPIDOMICS)
HAS_ALL_DATA = HAS_REAL_DATA and os.path.exists(SAMPLE_LINKS)
from opal.core_utils import llm_available
HAS_LLM = llm_available()

requires_real_data = pytest.mark.skipif(not HAS_REAL_DATA, reason="Real data files not in data/")
requires_all_data = pytest.mark.skipif(not HAS_ALL_DATA, reason="Not all data files present in data/")
requires_llm = pytest.mark.skipif(not HAS_LLM, reason="No LLM credentials configured")


@pytest.fixture
def fresh_store(tmp_path):
    """A fresh knowledge store in a temp directory."""
    from opal.knowledge.knowledge_store import KnowledgeStore
    return KnowledgeStore(str(tmp_path / "test_store.jsonl"))


@pytest.fixture
def store_with_proteomics(tmp_path):
    """A store pre-populated with a proteomics dataset entry."""
    from opal.knowledge.knowledge_store import KnowledgeStore
    store = KnowledgeStore(str(tmp_path / "test_store.jsonl"))
    entry_id = store.write_entry(
        entry_type="dataset",
        content=f"Proteomics: 2759 proteins, Control/Oscillation, timepoints 3.5-72hr",
        source_user="jeff",
        metadata={"file_path": PROTEOMICS},
    )
    return store, entry_id
