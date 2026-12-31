"""The `atlas` command, `atlas connect`, and the standard-library-only startup they rely on."""

import json
import os
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest

import atlas
from atlas import connect, entrypoint
from atlas._filelock import FileLockTimeout, exclusive_file_lock
from atlas.mcp_living import daemon_options, parse_place

REPO = Path(__file__).resolve().parents[2]
HEAVY = ("numpy", "scipy", "torch", "onnxruntime", "atlas.engine")


@pytest.fixture(autouse=True)
def lock_dir(tmp_path_factory, monkeypatch):
    """The locks of one test: outside its project folder, and outside the user's real cache."""
    folder = tmp_path_factory.mktemp("cache") / "locks"
    monkeypatch.setenv("ATLAS_LOCK_DIR", str(folder))
    return folder


def run_python(code: str) -> str:
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def server_entry(root: Path) -> dict:
    return {"command": sys.executable, "args": ["-B", "-P", "-m", "atlas.entrypoint", "mcp", str(root.resolve())]}


def files(root: Path) -> set[str]:
    """Everything in the folder."""
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def run_connect(root: Path, harness: str = "auto") -> int:
    return entrypoint.main(["connect", str(root), "--harness", harness])


# --- startup ---------------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["atlas", "atlas.entrypoint", "atlas.connect", "atlas._filelock"])
def test_startup_modules_import_only_the_standard_library(module):
    assert run_python(f"import sys, {module}; print([m for m in {HEAVY} if m in sys.modules])") == "[]"


def test_submodules_are_reachable_after_a_bare_import():
    assert run_python("import atlas; print(atlas.snapshot.AtlasSnapshot.__name__)") == "AtlasSnapshot"


def test_unknown_package_attribute_is_an_attribute_error():
    with pytest.raises(AttributeError, match="no_such_name"):
        atlas.no_such_name


# --- command dispatch ------------------------------------------------------------------------

def test_help_lists_living_and_standard_commands(capsys):
    assert entrypoint.main(["--help"]) == 0
    text = capsys.readouterr().out
    for command in (*entrypoint.COMMANDS, *entrypoint.STANDARD_COMMANDS):
        assert f"atlas {command}" in text


def test_unknown_command_explains_itself_on_stderr(capsys):
    assert entrypoint.main(["no-such-thing"]) == 2
    out, err = capsys.readouterr()
    assert out == "" and "no-such-thing" in err


def test_a_missing_module_is_reported_but_a_missing_dependency_is_not_hidden(monkeypatch, capsys):
    def missing(name):
        def importer(_):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return importer

    monkeypatch.setattr(entrypoint, "import_module", missing("atlas.daemon"))
    assert entrypoint.main(["start", "."]) == 1
    assert "not available" in capsys.readouterr().err
    monkeypatch.setattr(entrypoint, "import_module", missing("numpy"))
    with pytest.raises(ModuleNotFoundError, match="numpy"):
        entrypoint.main(["start", "."])


def test_standard_commands_work_through_the_new_entrypoint(tmp_path, capsys):
    corpus, index = tmp_path / "corpus", tmp_path / "index"
    corpus.mkdir()
    (corpus / "tokens.md").write_text("Refresh tokens rotate every hour.\n", encoding="utf-8")
    assert entrypoint.main(["build", str(corpus), "--out", str(index)]) == 0
    (corpus / "billing.md").write_text("Invoices are sent on the first of the month.\n", encoding="utf-8")
    assert entrypoint.main(["maintain", str(index), "--sync", str(corpus)]) == 0
    capsys.readouterr()
    assert entrypoint.main(["orient", str(index), "when are invoices sent", "--json"]) == 0
    assert "billing.md" in capsys.readouterr().out
    assert entrypoint.main(["info", str(index)]) == 0
    assert json.loads(capsys.readouterr().out)["total_unit_records"] == 2


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus/tokens.md").write_text("Refresh tokens rotate every hour.\n", encoding="utf-8")
    return tmp_path / "corpus"


def refused(capsys, *argv) -> str:
    with pytest.raises(SystemExit) as stop:
        entrypoint.main([*map(str, argv)])
    assert stop.value.code == 2
    return capsys.readouterr().err


def test_build_takes_index_for_out_but_not_two_different_folders(corpus, tmp_path, capsys):
    one, two = tmp_path / "one", tmp_path / "two"
    assert entrypoint.main(["build", str(corpus), "--index", str(one)]) == 0
    assert entrypoint.main(["build", str(corpus), "--out", str(two)]) == 0
    ids = [json.loads((index / "manifest.json").read_bytes())["encoder_id"] for index in (one, two)]
    assert ids[0] == ids[1]
    assert entrypoint.main(["build", str(corpus), "--out", str(one), "--index", str(two / ".." / "one")]) == 0  # the same folder
    before = {index: files(index) for index in (one, two)}
    said = refused(capsys, "build", corpus, "--out", one, "--index", tmp_path / "three")
    assert "--out" in said and "--index" in said and "different folders" in said
    assert "required: --out" in refused(capsys, "build", corpus)
    assert {index: files(index) for index in (one, two)} == before and not (tmp_path / "three").exists()


def test_build_with_onnx_is_the_build_with_bge_and_a_model(corpus, tmp_path, capsys, monkeypatch):
    import atlas.__main__ as standard

    made, local = [], []
    encoder = lambda dim: standard.HashingEncoder(dim=dim, version=2)
    monkeypatch.setattr(standard, "make_bge_onnx_encoder", lambda model, dim: made.append((model, dim)) or encoder(dim))
    monkeypatch.setattr(standard, "_make_encoder", lambda name, dim=256, **_: local.append((name, dim)) or encoder(dim))
    model = tmp_path / "model.onnx"
    for n, named in enumerate((["--encoder", "onnx"], ["--encoder", "bge"], [])):
        assert entrypoint.main(["build", str(corpus), "--index", str(tmp_path / f"i{n}"), *named, "--onnx-model", str(model)]) == 0
    assert made == [(model, 384)] * 3 and local == []
    assert entrypoint.main(["build", str(corpus), "--out", str(tmp_path / "local"), "--encoder", "bge"]) == 0
    assert local == [("bge", 384)] and len(made) == 3  # without a model file it is the local transformer, as before
    assert "--onnx-model PATH" in refused(capsys, "build", corpus, "--out", tmp_path / "none", "--encoder", "onnx")
    assert len(made) == 3 and len(local) == 1 and not (tmp_path / "none").exists()
    with pytest.raises(SystemExit, match="cannot combine with --encoder hash"):
        entrypoint.main(["build", str(corpus), "--out", str(tmp_path / "none"), "--encoder", "hash", "--onnx-model", str(model)])


@pytest.mark.parametrize("command", ["start", "mcp", "daemon"])
def test_a_living_index_takes_bge_for_onnx_and_needs_its_model(corpus, tmp_path, capsys, command):
    model = str(tmp_path / "model.onnx")
    said = [parse_place(command, [str(corpus), *named, "--onnx-model", model], options=True)[1]
            for named in (["--encoder", "bge"], ["--encoder", "onnx"], [])]
    assert [args.encoder for args in said] == ["onnx"] * 3
    assert len({tuple(daemon_options(args)) for args in said}) == 1 and "--encoder=onnx" in daemon_options(said[0])
    for name in ("bge", "onnx"):
        with pytest.raises(SystemExit) as stop:
            parse_place(command, [str(corpus), "--encoder", name], options=True)
        err = capsys.readouterr().err
        assert stop.value.code == 2 and f"atlas {command}: error" in err and "--onnx-model PATH go together" in err
    assert not (corpus / ".atlas").exists()


@pytest.mark.parametrize("command", ["start", "mcp"])
def test_bge_without_a_model_is_refused_by_the_command_itself(corpus, command):
    done = subprocess.run([sys.executable, "-m", "atlas.entrypoint", command, str(corpus), "--encoder", "bge"], cwd=REPO,
                          capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout) == (2, "") and "--onnx-model PATH" in done.stderr and not (corpus / ".atlas").exists()


@pytest.mark.parametrize("command, more", [
    ("build", ["--encoder", "onnx"]), ("build", ["--encoder", "bge"]), ("start", ["--encoder", "bge"]), ("start", []),
    ("mcp", ["--encoder", "bge"]), ("mcp", ["--encoder", "onnx"])])
def test_a_model_that_is_not_there_is_refused_before_anything_is_written(corpus, tmp_path, command, more):
    index = tmp_path / "index"
    (tmp_path / "folder.onnx").mkdir()
    for model in (tmp_path / "missing" / "model.onnx", tmp_path / "folder.onnx"):
        done = subprocess.run([sys.executable, "-m", "atlas.entrypoint", command, str(corpus), "--index", str(index), *more,
                               "--onnx-model", str(model)], cwd=REPO, capture_output=True, text=True, timeout=120)
        assert done.returncode != 0 and done.stdout == "" and "Traceback" not in done.stderr
        assert "--onnx-model: ONNX model not found" in done.stderr and str(model) in done.stderr and ".onnx file" in done.stderr
        assert not index.exists() and not (corpus / ".atlas").exists()  # neither settings, nor a background process


def test_build_says_so_if_the_model_has_no_tokenizer(corpus, tmp_path, monkeypatch):
    from atlas import embed

    monkeypatch.setattr(embed, "discover_default_bge_snapshot", lambda: None)
    (tmp_path / "model.onnx").write_bytes(b"\x08")
    with pytest.raises(SystemExit, match="tokenizer.json not found"):
        entrypoint.main(["build", str(corpus), "--out", str(tmp_path / "index"), "--onnx-model", str(tmp_path / "model.onnx")])
    assert not (tmp_path / "index").exists()


# --- atlas connect ---------------------------------------------------------------------------

def test_claude_is_the_default_and_a_second_run_changes_nothing(tmp_path, capsys):
    assert run_connect(tmp_path) == 0
    path = tmp_path / ".mcp.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"mcpServers": {"atlas": server_entry(tmp_path)}}
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert run_connect(tmp_path) == 0
    assert "already connected" in capsys.readouterr().out
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert files(tmp_path) == {".mcp.json"}  # no temporary files left


def test_cursor_keeps_other_servers_and_settings(tmp_path):
    path = tmp_path / ".cursor" / "mcp.json"
    path.parent.mkdir()
    existing = {"note": "caf\u00e9", "mcpServers": {"github": {"url": "https://example.test/mcp"}}}
    path.write_text(json.dumps(existing, indent=4, ensure_ascii=False), encoding="utf-8")
    assert run_connect(tmp_path, "cursor") == 0
    text = path.read_text(encoding="utf-8")
    existing["mcpServers"]["atlas"] = server_entry(tmp_path)
    assert json.loads(text) == existing
    assert "caf\u00e9" in text and '\n    "note"' in text  # same characters and indentation


def test_opencode_entry_in_both_config_layouts(tmp_path):
    path = tmp_path / "opencode.json"
    command = [sys.executable, *server_entry(tmp_path)["args"]]
    assert run_connect(tmp_path, "opencode") == 0
    # OpenCode 2 groups servers under `mcp.servers`: what a new file gets, exactly as `opencode mcp add` writes it
    entry, other = {"type": "local", "command": command}, {"type": "local", "command": ["other"]}
    assert json.loads(path.read_bytes()) == {"mcp": {"servers": {"atlas": entry}}}
    old = {**other, "enabled": True}  # a file in the older layout keeps it
    for before, after in (({"mcp": {"servers": {"other": other}}}, {"mcp": {"servers": {"other": other, "atlas": entry}}}),
                          ({"mcp": {"other": old}}, {"mcp": {"other": old, "atlas": {**entry, "enabled": True}}}),
                          ({"model": "x"}, {"model": "x", "mcp": {"servers": {"atlas": entry}}})):
        path.write_text(json.dumps(before), encoding="utf-8")
        for _ in range(2):
            assert run_connect(tmp_path, "opencode") == 0
            assert json.loads(path.read_bytes()) == after


@pytest.mark.parametrize("harness, name, content", [
    ("opencode", "opencode.json", '{\n  // my model\n  "model": "x"\n}\n'),
    ("opencode", "opencode.json", '{"model": "x",}'),
    ("opencode", "opencode.jsonc", '{"model": "x"} // note'),
    ("claude", ".mcp.json", '{"mcpServers": {"atlas": {"command": "mine"}}}'),
    ("claude", ".mcp.json", '{"mcpServers": {"a": {}, "a": {}}}'),
    ("claude", ".mcp.json", '{"mcpServers": []}'),
    ("claude", ".mcp.json", '[]'),
    ("opencode", "opencode.json", '{"mcp": {"atlas": {"type": "remote", "url": "https://example.test"}}}'),
    ("codex", ".codex/config.toml", '[mcp_servers.atlas]\ncommand = "mine"\n'),
    ("codex", ".codex/config.toml", 'model = \n'),
    ("codex", ".codex/config.toml", 'mcp_servers = { other = { command = "x" } }\n'),
])
def test_conflicting_or_unsafe_files_are_left_untouched(tmp_path, capsys, harness, name, content):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(content.encode())
    assert run_connect(tmp_path, harness) == 1
    assert path.read_bytes() == content.encode()
    assert files(tmp_path) == {name}
    err = capsys.readouterr().err
    assert "was not changed" in err and "atlas.entrypoint" in err  # says why and prints what to paste


@pytest.mark.parametrize("existing", [
    b'# my settings\nmodel = "x"  # keep\n\n[mcp_servers.other]\ncommand = "o"\n',
    b'# windows file\r\nmodel = "x"\r\n',
    b'model = "x" # no final newline',
    b"",
])
def test_codex_append_preserves_every_existing_byte(tmp_path, existing):
    path = tmp_path / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_bytes(existing)
    assert run_connect(tmp_path, "codex") == 0
    merged = path.read_bytes()
    assert merged.startswith(existing)
    expected = tomllib.loads(existing.decode())
    expected.setdefault("mcp_servers", {})["atlas"] = server_entry(tmp_path)
    assert tomllib.loads(merged.decode()) == expected
    if b"\r\n" in existing:
        assert merged.count(b"\n") == merged.count(b"\r\n")
    assert run_connect(tmp_path, "codex") == 0
    assert path.read_bytes() == merged


def test_auto_connects_every_agent_found_and_reports_a_refusal(tmp_path, capsys):
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".cursor").mkdir()
    (tmp_path / "opencode.json").write_text("{} // comment", encoding="utf-8")
    assert run_connect(tmp_path) == 1
    out, err = capsys.readouterr()
    assert "Codex CLI: connected" in out and "Cursor: connected" in out and "OpenCode" in err
    assert (tmp_path / ".codex/config.toml").exists() and (tmp_path / ".cursor/mcp.json").exists()
    assert not (tmp_path / ".mcp.json").exists()


def test_the_printed_snippets_are_valid_settings(tmp_path):
    command = connect.server_command(tmp_path, python='C:\\Program Files\\Py "3"\\python.exe')
    assert tomllib.loads(connect.snippet("codex", command))["mcp_servers"]["atlas"]["command"] == command[0]
    assert json.loads(connect.snippet("opencode", command))["mcp"]["servers"]["atlas"]["command"] == command


def test_relative_and_linked_folders_connect_but_linked_settings_do_not(tmp_path, monkeypatch):
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    project.mkdir(), elsewhere.mkdir()
    monkeypatch.chdir(tmp_path)
    command = connect.server_command(project)
    assert connect.connect(Path("project"), "claude", command) == "connected"
    if sys.platform == "win32":  # a junction needs no special rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(project / ".cursor"), str(elsewhere)], check=True, capture_output=True)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(tmp_path / "alias"), str(project)], check=True, capture_output=True)
    else:
        (project / ".cursor").symlink_to(elsewhere, target_is_directory=True)
        (tmp_path / "alias").symlink_to(project, target_is_directory=True)
    assert connect.connect(tmp_path / "alias", "claude", command) == "already connected"
    with pytest.raises(connect.ConnectRefused, match="link"):
        connect.connect(project, "cursor", command)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace an open file")
def test_a_settings_file_that_is_briefly_open_is_still_updated(tmp_path):
    path = tmp_path / ".mcp.json"
    path.write_text("{}", encoding="utf-8")
    fh = open(path, "rb")
    closer = threading.Timer(0.3, fh.close)
    closer.start()
    try:
        assert connect.connect(tmp_path, "claude", connect.server_command(tmp_path)) == "connected"
    finally:
        closer.join()
    assert files(tmp_path) == {".mcp.json"}


# --- several commands at once ----------------------------------------------------------------

def python_process(code: str, *args: object) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8")


def test_the_lock_is_one_file_per_settings_file_in_the_users_cache(tmp_path, monkeypatch, lock_dir):
    path = tmp_path / ".mcp.json"
    lock = connect.lock_path(path)
    assert lock.parent == lock_dir and lock == connect.lock_path(tmp_path / "x" / ".." / ".mcp.json")
    assert lock != connect.lock_path(tmp_path / "opencode.json")
    assert run_connect(tmp_path) == 0 and list(lock_dir.iterdir()) == [lock]
    monkeypatch.delenv("ATLAS_LOCK_DIR")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert connect.lock_path(path) == tmp_path / "home/.cache/atlas/locks" / lock.name


def hold_lock(path: Path) -> subprocess.Popen:
    """Another process that has the lock on `path` until it is killed."""
    holder = python_process("import sys, time; from atlas._filelock import exclusive_file_lock\n"
                            "with exclusive_file_lock(sys.argv[1]): print('held', flush=True); time.sleep(60)", path)
    assert holder.stdout.readline() == "held\n"
    return holder


def connect_at_once(root: Path, *pythons: str) -> list[tuple[int, str, str]]:
    """Real `atlas connect` commands, all waiting for the lock before any may proceed."""
    code = ("import sys; from atlas import connect; real = connect.exclusive_file_lock; connect.LOCK_TIMEOUT_S = 60\n"
            "def announced(*a): print('waiting', flush=True); return real(*a)\n"
            "connect.exclusive_file_lock = announced\n"
            "sys.exit(connect.cmd_connect([sys.argv[1], '--harness', 'claude', '--python', sys.argv[2]]))")
    lock = connect.lock_path(root / ".mcp.json")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(lock):
        running = [python_process(code, root, python) for python in pythons]
        assert [p.stdout.readline() for p in running] == ["waiting\n"] * len(running)
        assert not (root / ".mcp.json").exists()
    return [(p.returncode, out, err) for p in running for out, err in [p.communicate(timeout=60)]]


def test_identical_concurrent_commands_write_once_and_all_succeed(tmp_path):
    done = connect_at_once(tmp_path, *[sys.executable] * 4)
    assert [code for code, _, _ in done] == [0] * 4, done
    assert sorted("already connected" in out for _, out, _ in done) == [False, True, True, True]
    assert json.loads((tmp_path / ".mcp.json").read_bytes()) == {"mcpServers": {"atlas": server_entry(tmp_path)}}
    assert files(tmp_path) == {".mcp.json"}


def test_conflicting_concurrent_commands_keep_one_and_refuse_the_other(tmp_path):
    pythons = [sys.executable + "-one", sys.executable + "-two"]
    done = connect_at_once(tmp_path, *pythons)
    assert sorted(code for code, _, _ in done) == [0, 1]
    winner = [code for code, _, _ in done].index(0)
    assert "different 'atlas' entry" in done[1 - winner][2]
    assert json.loads((tmp_path / ".mcp.json").read_bytes())["mcpServers"]["atlas"]["command"] == pythons[winner]


def test_a_lock_blocks_while_its_holder_lives_and_not_after_a_crash(tmp_path, monkeypatch, capsys):
    path = tmp_path / ".mcp.json"
    path.write_bytes(b"{}")
    lock = connect.lock_path(path)
    lock.parent.mkdir(parents=True)
    holder = hold_lock(lock)
    try:
        monkeypatch.setattr(connect, "LOCK_TIMEOUT_S", 0.1)
        assert run_connect(tmp_path, "claude") == 1
        assert "another `atlas connect`" in capsys.readouterr().err and path.read_bytes() == b"{}"
        started = time.monotonic()
        with pytest.raises(FileLockTimeout), exclusive_file_lock(lock, timeout_s=0.2):
            pass
        assert 0.2 <= time.monotonic() - started < 5
    finally:
        holder.kill()
        holder.communicate()
    assert lock.exists()  # left behind, as after a crash
    monkeypatch.setattr(connect, "LOCK_TIMEOUT_S", 5.0)
    assert run_connect(tmp_path, "claude") == 0


@pytest.mark.parametrize("failures", [3, 1000], ids=["brief", "persistent"])
def test_a_windows_sharing_violation_is_retried_then_refused(tmp_path, monkeypatch, capsys, failures):
    path, real, calls = tmp_path / ".mcp.json", os.replace, []
    path.write_bytes(b"{}")

    def replace(source, target):
        calls.append(target)
        if len(calls) <= failures:
            raise PermissionError(13, "The process cannot access the file")
        real(source, target)

    monkeypatch.setattr(connect, "_WINDOWS", True)
    monkeypatch.setattr(connect.os, "replace", replace)
    monkeypatch.setattr(connect.time, "sleep", lambda _: None)
    assert run_connect(tmp_path, "claude") == (failures > 3)
    if failures == 3:
        assert len(calls) == 4 and "atlas" in json.loads(path.read_bytes())["mcpServers"]
    else:
        assert len(calls) == 50 and path.read_bytes() == b"{}"
        assert "close that program" in capsys.readouterr().err
    assert files(tmp_path) == {".mcp.json"}


def test_python_override_is_used(tmp_path):
    assert entrypoint.main(["connect", str(tmp_path), "--python", sys.executable + "-other"]) == 0
    assert json.loads((tmp_path / ".mcp.json").read_bytes())["mcpServers"]["atlas"]["command"].endswith("-other")


def test_a_connection_ends_with_what_to_tell_the_agent_unless_it_was_refused(tmp_path, capsys):
    assert run_connect(tmp_path) == 0
    out, err = capsys.readouterr()
    assert connect.AGENT_HINT in out and "AGENTS.md" in out and "uvx" not in err
    assert connect.AGENT_HINT.count("\n") == 3 and all(f"atlas_{t}" in out for t in ("map", "open", "changes", "trace"))
    (tmp_path / ".mcp.json").write_text("[]", encoding="utf-8")
    assert run_connect(tmp_path) == 1
    assert "AGENTS.md" not in capsys.readouterr().out


@pytest.mark.parametrize("python, ephemeral", [
    ("/home/a/.cache/uv/archive-v0/x1Y/bin/python", True), ("C:\\Users\\a\\AppData\\Local\\uv\\cache\\archive-v0\\x\\Scripts\\python.exe", True),
    ("/home/a/.cache/pipx/0f3/bin/python", True), ("/home/a/.local/share/uv/tools/latent-atlas/bin/python", False),
    ("/home/a/.local/share/pipx/venvs/latent-atlas/bin/python", False), ("/work/shop/.venv/bin/python", False),
])
def test_a_python_that_a_cache_cleanup_deletes_is_connected_only_by_force(tmp_path, capsys, monkeypatch, python, ephemeral):
    assert entrypoint.main(["connect", str(tmp_path), "--python", python]) == int(ephemeral)
    refused = capsys.readouterr().err
    assert ("uv tool install" in refused and "--force" in refused) == ephemeral == (files(tmp_path) == set())
    write, told = connect._write_atomic, []
    monkeypatch.setattr(connect, "_write_atomic", lambda *a: told.append(capsys.readouterr().err) or write(*a))
    assert entrypoint.main(["connect", str(tmp_path), "--python", python, "--force"]) == 0
    assert not ephemeral or "uv tool install" in told[0]  # the warning came before the file was written
    assert json.loads((tmp_path / ".mcp.json").read_bytes())["mcpServers"]["atlas"]["command"] == python


def test_an_index_kept_elsewhere_is_in_the_settings_and_needs_no_gitignore(tmp_path, capsys):
    root, outside = tmp_path / "project", tmp_path / "indexes" / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    run = lambda harness, index: entrypoint.main(["connect", str(root), "--harness", harness, "--index", str(index)])
    assert run("opencode", tmp_path / "indexes" / "x" / ".." / "project") == 0
    err = capsys.readouterr().err
    assert ".gitignore" not in err and "ripgrep" not in err and "atlas_atlas_map" in err
    command = json.loads((root / "opencode.json").read_bytes())["mcp"]["servers"]["atlas"]["command"]
    assert command == [sys.executable, "-B", "-P", "-m", "atlas.entrypoint", "mcp", "--index", str(outside.resolve()), str(root.resolve())]
    assert parse_place("mcp", command[6:], options=True)[0] == (root.resolve(), outside.resolve())  # as the server reads it
    assert run("claude", root / "cache" / "atlas") == 0
    assert "`cache/atlas/` to .gitignore" in capsys.readouterr().err  # inside the folder it could still be committed
    for index in (root, tmp_path):  # the server would not start
        with pytest.raises(SystemExit):
            run("cursor", index)
    assert not (root / ".cursor").exists()


def test_opencode_is_told_that_it_searches_an_index_in_the_folder(tmp_path, capsys):
    (tmp_path / "opencode.json").write_text("{}", encoding="utf-8")
    assert run_connect(tmp_path) == 0  # also when it was detected, not named
    err = capsys.readouterr().err
    assert "ripgrep" in err and "--index PATH" in err and "atlas_atlas_map" in err
    assert run_connect(tmp_path, "claude") == 0 and "ripgrep" not in capsys.readouterr().err


def test_warns_only_when_git_would_commit_the_index(tmp_path, capsys):
    run_connect(tmp_path)
    assert ".gitignore" not in capsys.readouterr().err  # not a repository
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    run_connect(tmp_path)
    assert ".gitignore" in capsys.readouterr().err
    (tmp_path / ".gitignore").write_text(".atlas/\n", encoding="utf-8")
    run_connect(tmp_path)
    assert ".gitignore" not in capsys.readouterr().err
