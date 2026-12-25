"""GPU guard: limits, sticky trips, and the shared lease. Only hardware readings (nvidia-smi, RAM, clock) are scripted."""
import json
import os
from time import perf_counter
from types import SimpleNamespace

import pytest

import atlas.gpu_guard as gg

IDLE = {"project": "Own", "agent": "own-agent", "state": "idle", "status": "idle", "owner_token": None}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in [k for k in os.environ if k.startswith("ATLAS_GPU_")]:
        monkeypatch.delenv(key)


@pytest.fixture
def hardware(monkeypatch):
    """Scripted sensors: set `temp` / `ram`; an exception is raised in place of a reading."""
    now = SimpleNamespace(temp=60.0, ram=8.0, polls=0)

    def telemetry(**_):
        now.polls += 1
        if isinstance(now.temp, Exception):
            raise now.temp
        return gg.GpuTelemetry(timestamp=perf_counter(), gpu_index=0, name="gpu", temp_c=now.temp, power_w=30.0,
                               vram_used_mib=100.0, vram_total_mib=8192.0, ac_online=True)

    def ram():
        if isinstance(now.ram, Exception):
            raise now.ram
        return now.ram

    monkeypatch.setattr(gg, "query_gpu_telemetry", telemetry)
    monkeypatch.setattr(gg, "_host_ram_used_gib", ram)
    monkeypatch.setattr(gg, "time", SimpleNamespace(perf_counter=perf_counter, monotonic=lambda: 0.0, sleep=lambda s: None))
    return now


@pytest.fixture
def lease(tmp_path, monkeypatch):
    """A real lease directory holding this project's lease and one idle peer."""
    leases = tmp_path / "leases"
    leases.mkdir()
    own, peer = leases / "own_gpu.json", leases / "peer_gpu.json"
    own.write_text(json.dumps(IDLE), "utf-8")
    peer.write_text(json.dumps({"project": "Peer", "state": "idle", "status": "idle"}), "utf-8")
    monkeypatch.setenv("ATLAS_GPU_BRIDGE_LEASES_DIR", str(leases))
    monkeypatch.setenv("ATLAS_GPU_LEASE_NAME", own.name)
    monkeypatch.setattr(gg.subprocess, "check_output", lambda cmd, **_: "" if "apps" in " ".join(cmd) else "0, 0\n")
    return tmp_path / ".gpu_job.lock", own, peer


def test_limits_cannot_be_raised_or_made_invalid():
    guard = gg.GpuThermalGuard()
    assert (guard.max_ram_gib, guard.pace_ram_gib, guard.resume_ram_gib) == (56.0, 52.0, 50.0)
    for kw in ({"max_ram_gib": 56.1}, {"max_ram_gib": 0.0}, {"max_ram_gib": 16.0, "pace_ram_gib": 16.0, "resume_ram_gib": 10.0},
               {"poll_interval_s": float("nan")}, {"poll_interval_s": 3600.0}, {"soft_temp_c": float("inf")}):
        with pytest.raises(ValueError):
            gg.GpuThermalGuard(**kw)


@pytest.mark.parametrize("sensor,bad,message", [
    ("temp", 90.0, "thermal cutoff"), ("temp", RuntimeError("smi gone"), "smi gone"),
    ("ram", 60.0, "Host RAM cutoff"), ("ram", OSError("no meminfo"), "unavailable")])
def test_a_bad_reading_trips_the_burst_for_good(hardware, sensor, bad, message):
    guard = gg.GpuThermalGuard()
    with pytest.raises(RuntimeError, match=message):
        with guard:
            guard.checkpoint("healthy", force_poll=True)
            good = getattr(hardware, sensor)
            setattr(hardware, sensor, bad)
            with pytest.raises(RuntimeError, match=message):
                guard.checkpoint("bad", force_poll=True)
            setattr(hardware, sensor, good)  # recovery never clears the trip
            polls = hardware.polls
            with pytest.raises(RuntimeError, match="tripped"):
                guard.checkpoint("later", force_poll=True)
            assert hardware.polls == polls
    setattr(hardware, sensor, bad)
    with pytest.raises(RuntimeError, match=message):
        gg.GpuThermalGuard().admit()


def test_only_one_supervised_burst_at_a_time(hardware):
    guard = gg.GpuThermalGuard()
    with pytest.raises(RuntimeError, match="outside active supervision"):
        guard.checkpoint("early")
    for _ in range(2):  # re-entry after a clean exit is fine, nesting is not
        with guard:
            with pytest.raises(RuntimeError, match="nested admission refused"):
                guard.admit()
            guard.checkpoint("work")
    with pytest.raises(RuntimeError, match="outside active supervision"):
        guard.pace()


def test_lease_is_claimed_then_released_and_never_stolen(lease):
    lock, own, peer = lease
    read = lambda: json.loads(own.read_text("utf-8"))
    with gg._exclusive_gpu_lock(lock):
        assert (read()["state"], read()["pid"], bool(read()["owner_token"])) == ("busy", os.getpid(), True)
        with pytest.raises(RuntimeError, match="Another GPU job already holds"):
            with gg._exclusive_gpu_lock(lock):
                pytest.fail("two owners")
    assert (read()["state"], read()["owner_token"]) == ("idle", None)
    with pytest.raises(ValueError, match="boom"):
        with gg._exclusive_gpu_lock(lock):
            raise ValueError("boom")
    assert read()["state"] == "idle"
    with pytest.raises(RuntimeError, match="foreign lease left untouched"):
        with gg._exclusive_gpu_lock(lock):
            own.write_text(json.dumps({**IDLE, "state": "busy", "status": "busy", "owner_token": "foreign"}), "utf-8")
    assert read()["owner_token"] == "foreign"


@pytest.mark.parametrize("fault", ["busy peer", "no config"])
def test_lease_faults_refuse_the_job(lease, monkeypatch, fault):
    lock, own, peer = lease
    if fault == "busy peer":
        peer.write_text(json.dumps({"project": "Peer", "state": "busy", "status": "busy"}), "utf-8")
    else:
        monkeypatch.delenv("ATLAS_GPU_LEASE_NAME")
    with pytest.raises(RuntimeError):
        with gg._exclusive_gpu_lock(lock):
            pytest.fail("body must not run")
    assert json.loads(own.read_text("utf-8"))["state"] == "idle"


@pytest.mark.parametrize("apps,gpu,refusal", [
    ("{me}, 0\n", "0, 0\n", None), ("{other}, 512\n", "0, 0\n", "Foreign GPU compute process"),
    ("", "512, 0\n", "GPU is not exclusive"), ("[N/A]\n", "0, 0\n", "Unparseable"), ("", "bad\n", "Unparseable")])
def test_foreign_gpu_work_is_refused(monkeypatch, apps, gpu, refusal):
    outputs = iter([apps.format(me=os.getpid(), other=os.getpid() + 1), gpu])
    monkeypatch.setattr(gg.subprocess, "check_output", lambda *a, **k: next(outputs))
    if refusal is None:
        gg._verify_no_foreign_compute_apps()
    else:
        with pytest.raises(RuntimeError, match=refusal):
            gg._verify_no_foreign_compute_apps()
