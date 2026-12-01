"""Comprehensive mechanical, source-disconnected restart, authority, and lifecycle tests for ICICIAtlas."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_icici import DEFAULT_ATLAS_DIR, ICICIAtlas
from atlas_icici.schema import EXCLUDED_TITLE_WORDS


def test_counts_and_exclusions(atlas: ICICIAtlas) -> None:
    counts = atlas.custody.manifest["counts"]
    assert counts["admissible_docs"] == 17158, f"Expected 17158 admissible docs, got {counts['admissible_docs']}"
    assert counts["eligible_units"] == 4730606, f"Expected 4730606 eligible units, got {counts['eligible_units']}"
    assert counts["fine_regions"] >= 200
    assert counts["macro_regions"] >= 20
    assert atlas.state.n_docs == 17158
    for rec in atlas.custody.docs:
        low = rec["raw_title"].casefold()
        assert not any(w in low for w in EXCLUDED_TITLE_WORDS), f"Excluded title slipped in: {rec['doc_id']}"
    print("[PASS] counts and exclusions (17,158 docs / 4,730,606 units / 0 excluded)")


def test_title_repair(atlas: ICICIAtlas) -> None:
    for did, expected_sub in (
        ("rbi-md-169md", "Commercial Banks"),
        ("rbi-md-200md", "Small Finance Banks"),
        ("rbi-md-218md", "Payments Banks"),
        ("rbi-md-243md", "Local Area Banks"),
    ):
        idx = atlas.custody.doc_id_to_idx[did]
        title = atlas.custody.docs[idx]["title"]
        assert not title.lower().endswith(".pdf"), f"Title still raw PDF filename: {did} -> {title}"
        assert expected_sub.lower() in title.lower(), f"Expected {expected_sub!r} in {did} title: {title!r}"
    bad_md = sum(
        1 for rec in atlas.custody.docs
        if rec["doc_type"] == "rbi_master_direction" and rec["title"].lower().endswith(".pdf")
    )
    assert bad_md == 0, f"{bad_md} RBI Master Directions still have .PDF titles"
    print("[PASS] title repair (0/410 RBI Master Directions left with .PDF filenames)")


def test_authority_and_traps(atlas: ICICIAtlas) -> None:
    ctx = {
        row["doc_id"]: row
        for row in atlas.authority_context(
            ["rbi-notif-11998", "rbi-notif-12000", "rbi-notif-10743", "rbi-notif-10292", "rbi-notif-11566", "rbi-md-169md"]
        )
    }
    # Q23 & Q24: withdrawn with exact withdrawal notice pointer and abstain action.
    for did in ("rbi-notif-11998", "rbi-notif-12000"):
        row = ctx[did]
        assert row["status"] == "withdrawn", f"{did} expected withdrawn, got {row['status']}"
        assert row["action"] == "abstain_current_missing", f"{did} expected abstain, got {row['action']}"
        assert "withdrawn with effect" in row.get("withdrawal_snippet", "").lower(), f"{did} missing withdrawal snippet"

    # Q25: superseded (not falsely self-withdrawn on "Withdrawal of cash").
    assert ctx["rbi-notif-10743"]["status"] == "superseded", f"10743 got {ctx['rbi-notif-10743']['status']}"

    # Q26: older 2016 KYC edition resolves forward to 11566; 169md has parallel 2025 entity siblings.
    assert ctx["rbi-notif-10292"]["status"] in ("older_edition", "superseded", "likely_superseded_reissue")
    assert "rbi-notif-11566" in ctx["rbi-notif-10292"]["current_doc_ids"]
    assert ctx["rbi-notif-11566"]["status"] == "active"
    assert ctx["rbi-md-169md"]["status"] == "active"
    assert len(ctx["rbi-md-169md"]["sibling_doc_ids"]) >= 5, f"Expected parallel 2025 KYC siblings for 169md, got {ctx['rbi-md-169md']['sibling_doc_ids']}"
    print("[PASS] authority traps (Q23/Q24 withdrawal pointers, Q25 superseded, Q26 edition chain + 2025 entity siblings)")


def test_source_disconnected_latent_restart(atlas: ICICIAtlas) -> None:
    """Verify 100% of orient_latent runs in a fresh process that can ONLY open atlas_latent.npz."""
    queries = [
        "Is the 24x7 RTGS availability circular still in force?",
        "Give me the latest Master Direction on KYC.",
        "Walk me end-to-end through a name change for an NRI holding an NRE account.",
        "What is our internal policy on opening accounts for crypto or virtual digital asset exchanges?",
    ]
    q_vecs = [atlas.encode_query(q) for q in queries]
    expected = [atlas.state.orient_latent(v) for v in q_vecs]

    npz_path = (atlas.atlas_dir / "atlas_latent.npz").resolve()
    atlas_lane_root = str(Path(__file__).resolve().parent.parent)
    child_code = f"""
import codecs, json, os, sys, zipfile
import numpy as np
sys.path.insert(0, {atlas_lane_root!r})
from atlas_icici.state import LatentAtlasState

bank = os.path.abspath({str(npz_path)!r}).lower()
codecs.lookup("cp437")
payload = json.load(sys.stdin)

def audit(event, args):
    if event == "open":
        path, _, flags = args
        p = os.path.abspath(os.fsdecode(path)).lower()
        if p != bank or (flags & (os.O_WRONLY | os.O_RDWR)):
            raise PermissionError(f"Sandbox forbids opening {{p}}")
    if event.startswith(("socket.", "subprocess.")):
        raise PermissionError(f"Sandbox forbids {{event}}")

sys.addaudithook(audit)
st = LatentAtlasState.load(bank)
outs = []
for vec in payload["vectors"]:
    res = st.orient_latent(np.asarray(vec, dtype=np.float32))
    res.pop("latent_ms", None)
    outs.append(res)
print(json.dumps(outs))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        input=json.dumps({"vectors": [v.tolist() for v in q_vecs]}),
        text=True,
        capture_output=True,
        check=True,
    )
    got = json.loads(proc.stdout)
    for qi, (exp, act) in enumerate(zip(expected, got, strict=True)):
        exp_clean = {k: v for k, v in exp.items() if k != "latent_ms"}
        assert exp_clean == act, f"Source-disconnected restart mismatch on query {qi}"
    print("[PASS] source-disconnected latent-only restart parity (4/4 queries bit-identical under audit sandbox)")


def test_lifecycle_withdrawal_and_republish(atlas: ICICIAtlas) -> None:
    """Verify peer lifecycle rules on a temporary clone: withdrawal abstains, no reinstatement, verified-pin CAS."""
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td) / "atlas_copy"
        tmp_dir.mkdir()
        shutil.copy2(atlas.atlas_dir / "custody.sqlite3", tmp_dir / "custody.sqlite3")
        shutil.copy2(atlas.atlas_dir / "manifest.json", tmp_dir / "manifest.json")
        # Symlink or point to same latent npz (read-only).
        shutil.copy2(atlas.atlas_dir / "atlas_latent.npz", tmp_dir / "atlas_latent.npz")

        clone = ICICIAtlas.load(tmp_dir, encoder=atlas.encoder)
        try:
            # 1. Confirm older edition 10292 resolves to active 11566 initially.
            c0 = clone.authority_context(["rbi-notif-10292"])[0]
            assert c0["action"] == "quote_as_historical_only"
            assert "rbi-notif-11566" in c0["current_available_doc_ids"]

            # 2. Withdraw 11566 -> 10292 MUST abstain (never reinstate superseded older edition!).
            w_rec = clone.withdraw_source("rbi-notif-11566", expected_generation=1)
            assert w_rec["generation"] == 2
            c1 = clone.authority_context(["rbi-notif-10292"])[0]
            assert c1["action"] == "abstain_current_missing", f"Withdrawal reinstated older edition! {c1}"
            assert c1["current_available_doc_ids"] == []

            # 3. Direct open on withdrawn source must refuse.
            try:
                clone.open("rbi-notif-11566")
                raise AssertionError("open() should refuse withdrawn source")
            except ValueError:
                pass

            # 4. Stale CAS generation must refuse.
            try:
                clone.withdraw_source("rbi-notif-11566", expected_generation=1)
                raise AssertionError("Stale CAS expected_generation should fail")
            except RuntimeError:
                pass

            # 5. Wrong expected_pin on restoration must refuse.
            new_bytes = b"Verified restored KYC Master Direction payload (test fixture)."
            good_pin = sha256(new_bytes).hexdigest()
            try:
                clone.republish("rbi-notif-11566", new_bytes, expected_pin="0" * 64)
                raise AssertionError("Wrong expected_pin must refuse restoration")
            except ValueError:
                pass

            # 6. Verified pin restores availability and 10292 resolves again.
            r_rec = clone.republish("rbi-notif-11566", new_bytes, expected_pin=good_pin, expected_generation=2)
            assert r_rec["generation"] == 3 and r_rec["pin"] == good_pin
            c2 = clone.authority_context(["rbi-notif-10292"])[0]
            assert c2["action"] == "quote_as_historical_only"
            w_open = clone.open("rbi-notif-11566")
            assert w_open is not None and w_open["version"] == good_pin
            assert "restored KYC" in w_open["text"]
        finally:
            clone.close()
    print("[PASS] lifecycle rules (withdrawal abstains, no reinstatement, CAS head check, verified-pin restoration)")


def test_open_and_map_smoke(atlas: ICICIAtlas) -> None:
    text_map = atlas.map("Is the 24x7 RTGS availability circular still in force?")
    assert "rbi-notif-11998" in text_map
    assert "WITHDRAWN" in text_map
    assert "What seems absent" in text_map
    witness = atlas.open("rbi-notif-11998@0–400")
    assert witness is not None and "RTGS" in witness["text"]
    assert witness["status"] == "withdrawn"
    stats = atlas.stats()
    assert stats["latent_resident_mb"] < 700.0, f"Resident latent state too large: {stats['latent_resident_mb']} MB"
    print(f"[PASS] map + verified open smoke (latent resident={stats['latent_resident_mb']} MB, disk={stats['latent_disk_mb']} MB)")


def main() -> None:
    atlas = ICICIAtlas.load(DEFAULT_ATLAS_DIR, verify_latent_sha=True)
    try:
        test_counts_and_exclusions(atlas)
        test_title_repair(atlas)
        test_authority_and_traps(atlas)
        test_source_disconnected_latent_restart(atlas)
        test_lifecycle_withdrawal_and_republish(atlas)
        test_open_and_map_smoke(atlas)
        print("\nALL ICICI ATLAS MECHANICAL & CONTRACT TESTS PASSED.")
    finally:
        atlas.close()


if __name__ == "__main__":
    main()
