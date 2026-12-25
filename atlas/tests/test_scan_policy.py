"""Scan exclusions and Tier-1 bank states, driven through the scanner and both command-line entry points."""
import contextlib
import hashlib
import io
import shutil
from pathlib import Path

import pytest

from atlas import __main__ as main_mod
from atlas import cli as cli_mod
from atlas.chunk import compile_exclude_globs, parse_gitignore, scan_directory_sources
from atlas.kv_reader import KvBankStore
from atlas.snapshot import AtlasSnapshot


def put(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8", newline="\n")


def run(entry, *argv):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert entry([str(a) for a in argv]) == 0


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    put(root / "corpus", {"keep.md": "keep\n", "same.md": "unchanged\n", "sub/b.md": "b\n"})
    run(main_mod.main, "build", root / "corpus", "--out", root / "idx", "--encoder", "hash", "--dim", "64")
    return root


@pytest.fixture
def index(built, tmp_path):
    """A private copy of a real corpus and index, plus one sync command per entry point."""
    corpus, idx = (Path(shutil.copytree(built / name, tmp_path / name)) for name in ("corpus", "idx"))
    syncs = [(main_mod.main, "maintain", idx, "--sync", corpus), (cli_mod.main, "maintain", corpus, "--index", idx)]
    return corpus, idx, syncs


def test_gitignore_and_secret_defaults(tmp_path):
    put(tmp_path, {
        ".gitignore": "*.log\n/private/\n!.env\ngen/*\n!gen/keep.md\n", "a.md": "a", "x.log": "x", "private/p.md": "p",
        "sub/private/q.md": "q", "sub/.gitignore": "!keep.log\n", "sub/keep.log": "k", "gen/keep.md": "k",
        "gen/o.md": "o", ".env": "K=1", "cfg/.ENV.local": "K=1", ".env.example": "K=", "tls/Server.PEM": "k",
        "ssh/id_rsa": "k", "ssh/id_rsa.pub": "k", ".git/config": "x"})
    kept = {".gitignore", "a.md", "sub/private/q.md", "sub/.gitignore", "sub/keep.log", "gen/keep.md", ".env.example",
            "ssh/id_rsa.pub"}
    ids = lambda **kw: {s for s, _ in scan_directory_sources(str(tmp_path), **kw).sources}
    assert ids() == kept
    assert ids(ignore_secrets=False) == kept | {".env", "cfg/.ENV.local", "tls/Server.PEM", "ssh/id_rsa"}
    assert ids(exclude_globs=["gen", "/a.md"]) == kept - {"gen/keep.md", "a.md"}


def test_malformed_patterns_are_refused():
    for bad in ("[ab", "x\\", "[z-a]", "a//b", "a\x00b"):
        with pytest.raises(ValueError, match="line 2"):
            parse_gitignore("ok\n" + bad)
    for bad in ("", "[ab", "../x", "a\x00"):
        with pytest.raises(ValueError):
            compile_exclude_globs([bad])


@pytest.mark.parametrize("via", [0, 1], ids=["main", "cli"])
def test_new_exclusions_retire_sources_and_a_broken_policy_changes_nothing(index, via):
    corpus, idx, syncs = index
    put(corpus, {"sub/.gitignore": "[bad\n"})
    (corpus / "keep.md").unlink()
    before = (idx / "manifest.json").read_bytes()
    with pytest.raises(SystemExit, match="ignore rules"):
        run(*syncs[via])
    assert (idx / "manifest.json").read_bytes() == before
    put(corpus, {"sub/.gitignore": "# fine\n", ".gitignore": "same.md\n"})
    run(*syncs[via])
    assert AtlasSnapshot.load(idx).active_source_ids() == {".gitignore", "sub/.gitignore", "sub/b.md"}


@pytest.mark.parametrize("fault", ["missing", "corrupt", "vanished"])
def test_unavailable_linked_bank_is_refused_before_any_change(index, fault):
    corpus, idx, syncs = index
    bank = idx.parent / "bank"
    KvBankStore(bank, fingerprint=hashlib.sha256(b"fp").hexdigest())
    main_mod._link_kv_dir(idx, bank)
    if fault == "vanished":
        shutil.rmtree(bank)
    elif fault == "missing":
        (bank / "HEAD").unlink()
    else:
        (bank / "HEAD").write_bytes(b"{not json")
    before = (idx / "manifest.json").read_bytes()
    for cmd in (*syncs, (main_mod.main, "maintain", idx, "--withdraw", "keep.md")):
        with pytest.raises(SystemExit, match="Tier-1 KV bank at .* is unavailable"):
            run(*cmd)
    assert (idx / "manifest.json").read_bytes() == before
