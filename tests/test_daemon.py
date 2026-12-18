import json
import os
import stat
import subprocess
import sys
import threading
import time

import pytest

from hypo_harness import config, daemon


def _wait(pred, seconds=30.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A daemon server in a thread with a socket under tmp_path; always stopped (and the thread joined) at the end."""
    monkeypatch.delenv("HPH_NO_DAEMON")
    run_dir = tmp_path / "run"
    srv = daemon.Server(run_dir, idle=60, warm_model=False)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        assert _wait(lambda: daemon.ping(daemon.RunPaths(run_dir)) is not None), "daemon did not start"
        yield srv
    finally:
        srv.stop_flag = True
        t.join(timeout=15)
        assert not t.is_alive()


def test_eligibility_rules():
    for cmd in ("search", "list", "show", "datasets", "dataset", "reports", "api", "status", "doctor"):
        assert daemon.eligible([cmd, "x"]), cmd
    for cmd in ("db-import", "db-migrate", "db-export", "run", "web", "install", "uninstall", "daemon", "audit"):
        assert not daemon.eligible([cmd]), cmd
    assert not daemon.eligible([]) and not daemon.eligible(["search", "--help"]) and not daemon.eligible(["--version"])


def test_disabled_switch(monkeypatch):
    monkeypatch.setenv("HPH_NO_DAEMON", "1")
    assert daemon.disabled() and daemon.try_client(["status"]) is None
    monkeypatch.setenv("HPH_NO_DAEMON", "0")
    assert not daemon.disabled()


def test_socket_and_directory_permissions_and_pid_file(server):
    run = server.run
    assert stat.S_IMODE(os.stat(run.dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(run.sock).st_mode) == 0o600
    assert stat.S_ISSOCK(os.stat(run.sock).st_mode)
    assert int(run.pid.read_text()) == os.getpid()           # in-thread server: this process owns the lock


def test_request_runs_the_cli_and_returns_its_output(server, capsys):
    code = daemon.try_client(["api", "healthz"], server.run.dir)
    assert code == 0
    out = capsys.readouterr().out
    assert json.loads(out)["data"]["status"] == "ok"
    assert daemon.ping(server.run)["requests"] == 1


def test_exit_codes_and_stderr_are_forwarded(server, capsys):
    assert daemon.try_client(["show", "424242"], server.run.dir) == 1
    assert "no hypothesis with id 424242" in capsys.readouterr().err


def test_the_request_environment_selects_the_database(server, capsys, tmp_path, monkeypatch):
    from hypo_harness import db

    a, b = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    for path, n in ((a, 1), (b, 3)):
        for i in range(n):
            db.record_hypothesis(f"t{i}", "s", "n", "a", "d", db_path=path)
    counts = []
    for path in (a, b):
        monkeypatch.setenv("SQLITE_PATH", path)
        assert daemon.try_client(["list", "--json"], server.run.dir) == 0
        counts.append(len(json.loads(capsys.readouterr().out)))
    assert counts == [1, 3]
    assert "SQLITE_PATH" not in os.environ or os.environ["SQLITE_PATH"] == b       # the daemon restores its own environment after each request


def test_bypass_commands_are_refused_so_the_client_runs_them_itself(server):
    assert daemon._talk(server.run, {"op": "run", "argv": ["db-import"], "cwd": os.getcwd(), "env": {}})["bypass"] is True
    assert daemon.try_client(["db-import"], server.run.dir) is None


def test_bad_requests_get_an_error_not_a_crash(server):
    assert daemon._talk(server.run, {"op": "run", "argv": "search", "cwd": "/"})["ok"] is False
    assert daemon._talk(server.run, {"op": "nope"})["ok"] is False
    assert daemon.ping(server.run)["ok"]


def test_stale_code_makes_the_daemon_stop_and_the_client_run_cold(server, monkeypatch):
    monkeypatch.setattr(daemon, "_code_fingerprint", lambda: (("changed", 1, 1),))
    assert daemon.try_client(["api", "healthz"], server.run.dir) is None
    assert _wait(lambda: not server.run.sock.exists())


def test_stop_command_removes_the_socket(tmp_path, monkeypatch):
    monkeypatch.delenv("HPH_NO_DAEMON")
    run_dir = tmp_path / "run"
    srv = daemon.Server(run_dir, idle=60, warm_model=False)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        assert _wait(lambda: daemon.ping(daemon.RunPaths(run_dir)) is not None)
        assert daemon.stop(daemon.RunPaths(run_dir)) == 0
        assert _wait(lambda: not (run_dir / "hph.sock").exists())
    finally:
        srv.stop_flag = True
        t.join(timeout=15)


def test_idle_timeout_ends_the_daemon(tmp_path):
    run_dir = tmp_path / "run"
    srv = daemon.Server(run_dir, idle=1, warm_model=False)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        assert _wait(lambda: (run_dir / "hph.sock").exists())
        t.join(timeout=20)
        assert not t.is_alive() and not (run_dir / "hph.sock").exists() and not (run_dir / "hph.pid").exists()
    finally:
        srv.stop_flag = True
        t.join(timeout=15)


def test_long_socket_paths_work(tmp_path, monkeypatch):
    monkeypatch.delenv("HPH_NO_DAEMON")
    run_dir = tmp_path / ("deep-" * 12) / "run"
    assert len(str(run_dir / "hph.sock").encode()) > 104
    srv = daemon.Server(run_dir, idle=60, warm_model=False)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        assert _wait(lambda: daemon.ping(daemon.RunPaths(run_dir)) is not None)
    finally:
        srv.stop_flag = True
        t.join(timeout=15)


def test_a_second_server_does_not_start_while_one_holds_the_lock(server, capsys):
    assert daemon.Server(server.run.dir, idle=5, warm_model=False).serve() == 0
    assert "already running" in capsys.readouterr().out


def test_no_daemon_means_cold_fallback_and_one_spawn(tmp_path, monkeypatch):
    monkeypatch.delenv("HPH_NO_DAEMON")
    spawned = []
    monkeypatch.setattr(daemon, "spawn", lambda run: spawned.append(run.dir) or True)
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o700)
    assert daemon.try_client(["status"], run_dir) is None and len(spawned) == 1
    (run_dir / "hph.spawn").touch()                     # a daemon was started a moment ago: do not start another one
    assert daemon.try_client(["status"], run_dir) is None and len(spawned) == 1


def test_a_stale_socket_file_is_not_trusted(tmp_path, monkeypatch):
    monkeypatch.delenv("HPH_NO_DAEMON")
    monkeypatch.setattr(daemon, "spawn", lambda run: True)
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o700)
    (run_dir / "hph.sock").write_text("not a socket")
    assert daemon.try_client(["status"], run_dir) is None


def test_the_server_refuses_a_directory_open_to_others(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o777)
    os.chmod(run_dir, 0o777)
    assert daemon._private_dir(run_dir) and stat.S_IMODE(os.stat(run_dir).st_mode) == 0o700      # tightened, not trusted as it was


def test_spawned_daemon_process_end_to_end(tmp_path):
    """The real thing: `hph daemon start` in a subprocess, one request through the socket, then stop. The process never outlives the test."""
    run_dir = tmp_path / "run"
    env = {**os.environ, "HPH_DAEMON_WARM_MODEL": "0", "HPH_HOME": str(tmp_path / "home"), "HPH_NO_DAEMON": "", "HPH_DAEMON_IDLE_SECS": "120"}
    run = daemon.RunPaths(run_dir)
    pid = None
    try:
        proc = subprocess.run([sys.executable, "-c", "import sys; from hypo_harness.daemon import main; sys.exit(main(['start'], sys.argv[1]))", str(run_dir)],
                              env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
        assert proc.returncode == 0, proc.stderr
        st = daemon.ping(run)
        pid = st["pid"]
        assert pid != os.getpid() and "running" in proc.stdout
        resp = daemon._talk(run, {"op": "run", "argv": ["api", "healthz"], "cwd": str(tmp_path), "env": {}})
        assert json.loads(resp["stdout"])["data"]["status"] == "ok"
    finally:
        daemon.stop(run)
        if pid:
            assert _wait(lambda: not _alive(pid), 20), "daemon process still alive"


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_run_dir_comes_from_home_by_default(tmp_path):
    assert daemon.RunPaths().dir == tmp_path / "hph-home" / "run" == config.run_dir()
