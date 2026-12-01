"""Shared schema, constants, enums, and safety filters for the full ICICI latent atlas."""
from __future__ import annotations

from pathlib import Path
import re

# Default locations (all large binary artifacts live outside git under lsr_atlas_data).
ICICI_CORPUS_ROOT = Path("C:/corpus-data/icici-demo")
ENC_FULL_ROOT = Path("C:/Users/devan/lsr_atlas_data/enc_full/icici_full")
DEFAULT_ATLAS_DIR = Path("C:/Users/devan/lsr_atlas_data/atlas_icici")
TASKS_ICICI_ROOT = Path(__file__).resolve().parent.parent / "tasks" / "icici"

ATLAS_SCHEMA_VERSION = 1
SECTION_BLOCK_UNITS = 16
EMBED_DIM = 384

# Safety allowlist matching experiments/atlas_lane/bench/schema.py and e2e0/live_icici.py.
FORBIDDEN_PATH_RE = re.compile(
    r"confirm|holdout|sealed|(?<![a-z])(?:secrets?|credentials?|id_rsa|id_ed25519)(?![a-z])",
    re.I,
)
EXCLUDED_TITLE_WORDS = ("confirm", "holdout", "sealed")
KEY_MATERIAL_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{35}|"
    r"AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{30,})\b"
)

# Canonical issuer and document-type vocabularies (stored as int8 codes in latent state).
ISSUERS = (
    "rbi",
    "internal",
    "fiuind",
    "eba",
    "occ",
    "fincen",
    "bis",
    "other",
)
ISSUER_TO_ID = {name: i for i, name in enumerate(ISSUERS)}
ISSUER_LABELS = {
    "rbi": "RBI",
    "internal": "MCB Internal",
    "fiuind": "FIU-IND",
    "eba": "EBA (EU)",
    "occ": "OCC (US)",
    "fincen": "FinCEN (US)",
    "bis": "BIS",
    "other": "Other",
}

DOC_TYPES = (
    "rbi_master_direction",
    "rbi_master_circular",
    "rbi_notification",
    "rbi_bulletin",
    "rbi_faq_pub",
    "int_sop",
    "int_product_addendum",
    "int_branch_circular",
    "int_reference",
    "int_quick_reference",
    "int_aml_advisory",
    "int_knowledge_base",
    "int_training_case",
    "fiuind_aml",
    "eba_supervision",
    "occ_supervision",
    "fincen_aml",
    "bis_standard",
    "other",
)
DOC_TYPE_TO_ID = {name: i for i, name in enumerate(DOC_TYPES)}
DOC_TYPE_LABELS = {
    "rbi_master_direction": "RBI Master Direction",
    "rbi_master_circular": "RBI Master Circular",
    "rbi_notification": "RBI Notification",
    "rbi_bulletin": "RBI Bulletin",
    "rbi_faq_pub": "RBI FAQ/Publication",
    "int_sop": "MCB SOP",
    "int_product_addendum": "MCB Product Addendum",
    "int_branch_circular": "MCB Branch Circular",
    "int_reference": "MCB Reference Matrix",
    "int_quick_reference": "MCB Quick Reference",
    "int_aml_advisory": "MCB AML Advisory",
    "int_knowledge_base": "MCB Knowledge Base",
    "int_training_case": "MCB Training Case",
    "fiuind_aml": "FIU-IND AML/PMLA",
    "eba_supervision": "EBA Supervision",
    "occ_supervision": "OCC Supervision",
    "fincen_aml": "FinCEN AML",
    "bis_standard": "BIS Standard",
    "other": "Document",
}

# Authority precedence weights used ONLY to order representative exemplars inside a hit region
# (so primary regulations/SOPs/addenda/circulars surface ahead of synthetic training cases).
DOC_TYPE_EXEMPLAR_PRIORITY = {
    "rbi_master_direction": 1.00,
    "rbi_master_circular": 0.96,
    "rbi_notification": 0.90,
    "fiuind_aml": 0.92,
    "int_sop": 1.00,
    "int_product_addendum": 0.96,
    "int_branch_circular": 0.94,
    "int_reference": 0.98,
    "int_aml_advisory": 0.92,
    "int_quick_reference": 0.82,
    "int_knowledge_base": 0.72,
    "rbi_faq_pub": 0.78,
    "rbi_bulletin": 0.68,
    "eba_supervision": 0.82,
    "occ_supervision": 0.82,
    "fincen_aml": 0.82,
    "bis_standard": 0.80,
    "int_training_case": 0.50,
    "other": 0.60,
}

# Five natural corpus strata for multi-scale latent region clustering.
STRATA = (
    "rbi_master",       # RBI Master Directions & Master Circulars
    "rbi_circulars",    # RBI Notifications, Bulletins, FAQs, Publications
    "mcb_internal",     # MCB SOPs, Addenda, Branch Circulars, References, AML Advisories, KB, Cases
    "fiuind_statutory", # FIU-IND & Statutory AML/PMLA rules and updates
    "intl_supervision", # EBA, OCC, FinCEN, BIS international supervision/standards
)
STRATUM_TO_ID = {name: i for i, name in enumerate(STRATA)}
STRATUM_LABELS = {
    "rbi_master": "RBI Master Directions & Circulars",
    "rbi_circulars": "RBI Notifications & Circulars",
    "mcb_internal": "MCB Internal Policy & Operations",
    "fiuind_statutory": "FIU-IND & Statutory AML/PMLA",
    "intl_supervision": "International Supervision (EBA/OCC/FinCEN/BIS)",
}

# Target fine-region counts per stratum (total ~272 fine regions, grouped into ~28 macro territories).
STRATUM_FINE_K = {
    "rbi_master": 32,
    "rbi_circulars": 160,
    "mcb_internal": 28,
    "fiuind_statutory": 16,
    "intl_supervision": 36,
}
STRATUM_MACRO_K = {
    "rbi_master": 5,
    "rbi_circulars": 12,
    "mcb_internal": 5,
    "fiuind_statutory": 2,
    "intl_supervision": 4,
}

# Canonical authority status codes (stored as int8 in persistent latent state).
STATUS_NAMES = (
    "active",
    "withdrawn",
    "superseded",
    "older_edition",
    "likely_superseded_reissue",
    "possibly_superseded",
)
STATUS_TO_ID = {name: i for i, name in enumerate(STATUS_NAMES)}

# Authority event direction labels (zero-SGD BGE prototype directions).
AUTH_EVENTS = ("withdrawal", "supersession", "edition", "amendment", "restoration")

# Directed supersession / edition / sibling edge kinds (stored as int8 in CSR graphs).
EDGE_SUPERSEDES_STRONG = 1
EDGE_SUPERSEDES_SECTION = 2
EDGE_NEWER_EDITION = 3
EDGE_REISSUE = 4

# Cross-document bridge edge kinds (stored as int8 in T_bridge CSR).
BRIDGE_REG_BASIS = 1       # Internal doc -> cited regulatory authority
BRIDGE_FAMILY_LAYER = 2    # Same MCB procedure family (SOP <-> Addendum <-> Branch Circular <-> Reference)
BRIDGE_CIT_REF = 3         # Explicit ref_no citation between regulatory circulars
BRIDGE_LATENT_CROSS = 4    # Latent cross-stratum semantic bridge between nearest regions

# Family kinds.
FAMILY_KIND_NAMES = (
    "none",
    "rbi_edition_chain",
    "rbi_supersession_chain",
    "rbi_entity_siblings",
    "mcb_procedure_family",
    "mcb_reference_family",
    "mcb_aml_advisory_family",
)
FAMILY_KIND_TO_ID = {name: i for i, name in enumerate(FAMILY_KIND_NAMES)}


def map_doc_type(source: str, collection: str) -> str:
    src = (source or "").strip().lower()
    col = (collection or "").strip().lower()
    if src == "rbi":
        if col == "master_directions":
            return "rbi_master_direction"
        if col == "master_circulars":
            return "rbi_master_circular"
        if col == "notifications":
            return "rbi_notification"
        if col == "bulletins":
            return "rbi_bulletin"
        return "rbi_faq_pub"
    if src == "internal":
        mapping = {
            "sop": "int_sop",
            "product_addendum": "int_product_addendum",
            "branch_circular": "int_branch_circular",
            "reference": "int_reference",
            "quick_reference": "int_quick_reference",
            "aml_advisory": "int_aml_advisory",
            "knowledge_base": "int_knowledge_base",
            "training_case": "int_training_case",
        }
        return mapping.get(col, "other")
    if src == "fiuind":
        return "fiuind_aml"
    if src == "eba":
        return "eba_supervision"
    if src == "occ":
        return "occ_supervision"
    if src == "fincen":
        return "fincen_aml"
    if src == "bis":
        return "bis_standard"
    return "other"


def map_stratum(doc_type: str) -> str:
    if doc_type in ("rbi_master_direction", "rbi_master_circular"):
        return "rbi_master"
    if doc_type in ("rbi_notification", "rbi_bulletin", "rbi_faq_pub"):
        return "rbi_circulars"
    if doc_type.startswith("int_"):
        return "mcb_internal"
    if doc_type == "fiuind_aml":
        return "fiuind_statutory"
    return "intl_supervision"


def path_allowed(path: Path) -> bool:
    return all(
        not FORBIDDEN_PATH_RE.search(part)
        and part.casefold() not in {".git", ".env", ".claude", ".irys", ".mcp.json", "__pycache__", "internal_agenda.md"}
        and Path(part).suffix.casefold() not in {".pem", ".pfx", ".key", ".kdbx"}
        for part in path.parts
    )


def title_allowed(title: str) -> bool:
    low = (title or "").casefold()
    return not any(word in low for word in EXCLUDED_TITLE_WORDS)
