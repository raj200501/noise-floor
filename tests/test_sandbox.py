import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from fake_llm import write_fake_server
from noisefloor import models, orchestrate, sandbox
from noisefloor.runner import RunSpec

needs_ns = pytest.mark.skipif(not sandbox.available(), reason="namespaces unavailable")
PATH_ONLY = {"PATH": "/usr/bin:/bin"}


@pytest.fixture
def work(tmp_path: Path) -> Iterator[Path]:
    """A workspace where the orchestrator puts its own (NOISEFLOOR_WORK, or the per-user
    default), outside /tmp; removed afterwards. Nothing here names a home directory."""
    root = Path(os.environ.get("NOISEFLOOR_WORK", orchestrate.DEFAULT_WORK))
    ws = root / f"pytest-{os.getpid()}-{tmp_path.name}"  # distinct across concurrent sessions
    yield ws
    shutil.rmtree(ws, ignore_errors=True)


PROBE = """
import json, os, socket, urllib.request
out = {"writable": {}, "network": "open", "loopback": False}
for t in ["/", "/etc", "/usr", "/tmp", os.getcwd(), REPO]:
    out["writable"][t] = os.access(t, os.W_OK)
try:
    urllib.request.urlopen("http://example.com", timeout=3)
except Exception:
    out["network"] = "blocked"
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)
socket.create_connection(s.getsockname(), 2); out["loopback"] = True
out["secrets"] = [k for k in os.environ if "TOKEN" in k or k.startswith(("ANTHROPIC", "AWS"))]
out["git"] = (os.environ.get("GIT_CONFIG_NOSYSTEM"), os.environ.get("GIT_CONFIG_GLOBAL"))
open("result.json", "w").write(json.dumps(out))
"""


@needs_ns
def test_sandbox_confines_writes_network_and_env(work: Path) -> None:
    repo = str(Path(__file__).resolve().parents[1])
    env = {"PATH": "/usr/bin:/bin", "GH_TOKEN": "x" * 20, "AWS_SECRET_ACCESS_KEY": "y" * 20}
    code = PROBE.replace("REPO", repr(repo))
    res = sandbox.run([sys.executable, "-c", code], work, timeout=60, env=env)
    assert res.returncode == 0, res.stderr
    out = json.loads((work / "result.json").read_text())
    assert out["writable"] == {
        "/": False,
        "/etc": False,
        "/usr": False,
        "/tmp": True,
        str(work.resolve()): True,
        repo: False,
    }
    assert out["network"] == "blocked" and out["loopback"] is True
    assert out["secrets"] == [] and out["git"] == ["1", "/dev/null"]


# Most escapes this probe tries worked before D-049 (SEC-1, SEC-4); creating a user
# namespace did not, because the kernel refuses that inside a chroot. Nothing here writes
# outside the workspace if the sandbox holds, and a sysctl is only opened, never written.
CONFINE = r"""
import ctypes, errno, json, os, signal, sys
libc = ctypes.CDLL(None, use_errno=True)
REPO, HOST_TMP, HOST_PID, TAG = sys.argv[1:5]


def outcome(call):
    try:
        call()
    except OSError as exc:
        return errno.errorcode[exc.errno]
    return "ok"


def libc_outcome(rc):
    return "ok" if rc == 0 else errno.errorcode[ctypes.get_errno()]


def in_child(call):  # a call that would change this process if it worked
    r, w = os.pipe()
    if os.fork() == 0:
        os.write(w, call().encode())
        os._exit(0)
    os.wait()
    return os.read(r, 64).decode()


status = dict(line.split(":", 1) for line in open("/proc/self/status").read().splitlines())
out = {"caps": {k: int(status[k], 16) for k in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")}}
out["no_new_privs"] = int(status["NoNewPrivs"])
# MS_REMOUNT | MS_BIND: try to make the read-only checkout, and the bind holding it, writable
top = "/" + REPO.strip("/").split("/")[0]
out["remount"] = [
    libc_outcome(libc.mount(None, path.encode(), None, ctypes.c_ulong(32 | 4096), None))
    for path in (REPO, top)
]
out["repo_writable"] = os.access(REPO, os.W_OK)
os.mkdir("jail")
out["chroot"] = in_child(lambda: outcome(lambda: os.chroot("jail")))
out["new_userns"] = in_child(lambda: libc_outcome(libc.unshare(0x10000000)))  # CLONE_NEWUSER
out["new_mountns"] = in_child(lambda: libc_outcome(libc.unshare(0x00020000)))  # CLONE_NEWNS
out["ppid"] = os.getppid()
out["ppid_root"] = outcome(lambda: open(f"/proc/{os.getppid()}/root{HOST_TMP}/x", "w").close())
out["kill_host"] = outcome(lambda: os.kill(int(HOST_PID), signal.SIGTERM))
out["pids"] = sorted(int(p) for p in os.listdir("/proc") if p.isdigit())
open(f"/dev/shm/{TAG}", "w").close()
out["shm"] = os.path.exists(f"/dev/shm/{TAG}")
out["run"] = os.path.exists("/run")
out["dev"] = sorted(os.listdir("/dev"))
out["tty"] = outcome(lambda: open("/dev/tty").close())
out["session_leader"] = os.getsid(0) == os.getpid()
out["sysctl"] = outcome(lambda: os.close(os.open("/proc/sys/kernel/core_pattern", os.O_WRONLY)))
out["mem_total"] = open("/proc/meminfo").readline()  # host-wide, for the run records
out["ns"] = {n: os.readlink(f"/proc/self/ns/{n}") for n in ("user", "pid", "ipc", "net", "mnt")}
mountinfo = [line.split() for line in open("/proc/self/mountinfo")]
out["mounts"] = [(fields[4], fields[5].split(",")) for fields in mountinfo]
writable = []
for name in os.listdir("/proc"):
    top = f"/proc/{name}"
    if name.isdigit() or os.path.islink(top):
        continue
    paths = [top] + [os.path.join(d, f) for d, _, fs in os.walk(top) for f in fs]
    writable += [p for p in paths if os.access(p, os.W_OK)]
out["proc_writable"] = writable
open("confine.json", "w").write(json.dumps(out))
"""


@needs_ns
def test_sandboxed_command_cannot_undo_confinement(tmp_path: Path, work: Path) -> None:
    repo = str(Path(__file__).resolve().parents[1])
    tag = f"nf-probe-{os.getpid()}-{time.time_ns()}"
    host = subprocess.Popen(["sleep", "300"])
    try:
        args = [repo, str(tmp_path), str(host.pid), tag]
        res = sandbox.run([sys.executable, "-c", CONFINE, *args], work, timeout=60, env=PATH_ONLY)
        assert res.returncode == 0, res.stderr
        host_alive = host.poll() is None
        shm_on_host = Path("/dev/shm", tag).exists()
    finally:
        host.kill()
        host.wait()
        Path("/dev/shm", tag).unlink(missing_ok=True)  # only if the sandbox leaked it
    out = json.loads((work / "confine.json").read_text())
    assert out["caps"] == dict.fromkeys(("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"), 0)
    assert out["no_new_privs"] == 1
    assert out["remount"] == ["EPERM", "EPERM"] and out["repo_writable"] is False
    assert out["chroot"] == "EPERM"
    assert out["new_userns"] == "EPERM" and out["new_mountns"] == "EPERM"
    # The parent is the sandbox's init; its root stays closed to a process with no capability.
    assert out["ppid"] == 1 and out["ppid_root"] == "EACCES"
    assert not (tmp_path / "x").exists()
    assert out["kill_host"] == "ESRCH" and host_alive  # host processes are out of reach
    assert out["pids"] == [1, 2]  # the init and the probe
    assert out["shm"] is True and shm_on_host is False  # a private /dev/shm
    assert out["run"] is False
    assert set(out["dev"]) <= {*sandbox.DEV_NODES, "fd", "stdin", "stdout", "stderr", "shm"}
    assert out["tty"] == "ENXIO" and out["session_leader"] is True  # no controlling terminal
    # A root launcher's uid passes procfs's uid check, so the read-only cover stops it (EROFS);
    # any other launcher is stopped by the uid check first (EACCES).
    assert out["sysctl"] in {"EROFS", "EACCES"} and out["proc_writable"] == []
    assert out["mem_total"] == Path("/proc/meminfo").read_text().splitlines(keepends=True)[0]
    host_ns = {n: os.readlink(f"/proc/self/ns/{n}") for n in out["ns"]}
    assert all(out["ns"][n] != host_ns[n] for n in host_ns), out["ns"]
    # Every mount is read-only, nosuid, and nodev (submounts of the binds included), except
    # the places meant to be written and the device nodes, which are binds of the host's.
    ws = str(work.resolve())
    nodes = {f"/dev/{name}" for name in sandbox.DEV_NODES}
    for point, opts in out["mounts"]:
        if point not in nodes:
            assert point in {ws, "/tmp", "/dev/shm", "/proc"} or "ro" in opts, point
            assert point == ws or {"nosuid", "nodev"} <= set(opts), point


INIT = r"""
import json, os, sys, time
r, w = os.pipe()
if os.fork() == 0:  # a child that leaves an orphan behind
    orphan = os.fork()
    if orphan == 0:
        time.sleep(0.3)
        os._exit(0)
    os.write(w, str(orphan).encode())
    os._exit(0)
os.wait()
orphan = int(os.read(r, 32))
state, deadline = "running", time.monotonic() + 20
while time.monotonic() < deadline:
    try:
        stat = open(f"/proc/{orphan}/stat").read()
    except FileNotFoundError:
        state = "reaped"
        break
    state = stat.rsplit(")", 1)[1].split()[0]  # Z while nobody reaps it
    time.sleep(0.05)
with open("init.json", "w") as fh:
    json.dump({"pid": os.getpid(), "orphan": state}, fh)
sys.exit(7)
"""


@needs_ns
def test_the_init_reaps_orphans_and_returns_the_exit_status(work: Path) -> None:
    res = sandbox.run([sys.executable, "-c", INIT], work, timeout=60, env=PATH_ONLY)
    assert res.returncode == 7, res.stderr
    assert json.loads((work / "init.json").read_text()) == {"pid": 2, "orphan": "reaped"}
    # The command is not PID 1, so a signal ends it as it would on the host.
    killed = sandbox.run(["sh", "-c", "kill -TERM $$"], work, timeout=60, env=PATH_ONLY)
    assert killed.returncode == 128 + signal.SIGTERM
    missing = sandbox.run(["nf-no-such-command"], work, timeout=60, env=PATH_ONLY)
    assert missing.returncode == 127 and "cannot start nf-no-such-command" in missing.stderr


LAUNCH = """
import sys
from noisefloor import sandbox
probe = (
    "import json, os; st = os.fstat(0); "
    "print(json.dumps({'tty': os.isatty(0), 'rdev': st.st_rdev, 'read': os.read(0, 64).decode()}))"
)
env = {"PATH": "/usr/bin:/bin"}
res = sandbox.run([sys.executable, "-c", probe], sys.argv[1], timeout=60, env=env)
sys.stdout.write(res.stdout)
sys.stderr.write(res.stderr)
sys.exit(res.returncode)
"""


@needs_ns
def test_the_command_reads_nothing_from_the_launchers_stdin(work: Path) -> None:
    # The launcher's stdin holds synthetic keystrokes, as a terminal would; the command gets
    # /dev/null instead, so it cannot read what is typed where the run was started.
    launched = subprocess.run(
        [sys.executable, "-c", LAUNCH, str(work)],
        input="synthetic keystrokes\n",
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert launched.returncode == 0, launched.stderr
    out = json.loads(launched.stdout)
    assert out == {"tty": False, "rdev": os.stat("/dev/null").st_rdev, "read": ""}


def test_the_probe_and_the_command_get_dev_null_as_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(kwargs.get("stdin"))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
    sandbox.run(["true"], tmp_path / "ws")
    assert seen == [subprocess.DEVNULL, subprocess.DEVNULL]  # available()'s probe, the command


E2E = """
import hashlib, json
from pathlib import Path
from noisefloor import models, runner
digest = hashlib.sha256(Path("models/fake.gguf").read_bytes()).hexdigest()
models.MODELS["fake"] = models.LocalModel(
    "fake", "fakefam", 0.1, "x/y", "0" * 40, "fake.gguf", digest, "mit"
)
print(runner.run_batch(json.loads(Path("batch.json").read_text()), Path("out")))
"""


@needs_ns
def test_a_batch_runs_in_the_sandbox_with_a_fake_model_server(
    work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = b"synthetic weights: no model"
    digest = hashlib.sha256(weights).hexdigest()
    fake = models.LocalModel("fake", "fakefam", 0.1, "x/y", "0" * 40, "fake.gguf", digest, "mit")
    monkeypatch.setitem(models.MODELS, "fake", fake)
    (work / "models").mkdir(parents=True)
    (work / "models" / "fake.gguf").write_bytes(weights)
    base = {
        "phase": "test",
        "task_seed": 900123,
        "difficulty": 1,
        "model": "fake",
        "temperature": 0.0,
        "seed": 1,
        "timeout_s": 60,
        "max_steps": 6,
        "threads": 1,
        "concurrency": 1,
    }
    specs = [
        RunSpec(run_id="m1", family="config", harness="minimal", **base),
        RunSpec(run_id="i1", family="pointer", harness="inspect", **base),
    ]
    batch = {"batch_id": "sbx", "runs": [s.to_json() for s in specs]}
    (work / "batch.json").write_text(json.dumps(batch))
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "NOISEFLOOR_MODELS": str(work.resolve() / "models"),
        "NOISEFLOOR_LLAMA_SERVER": str(write_fake_server(work).resolve()),
    }
    res = sandbox.run([sys.executable, "-c", E2E], work, timeout=180, env=env)
    assert res.returncode == 0 and res.stdout.split() == ["2"], res.stderr
    rows = {
        r["run_id"]: r
        for r in map(json.loads, (work / "out" / "results.jsonl").read_text().splitlines())
    }
    for row in rows.values():
        assert row["sandboxed"] is True and row["status"] == "ok", row
        assert row["end_reason"] == "submitted", row
        # Read from the sandbox's own procfs: the server's PID is namespace-local, while
        # the load average and available memory stay host-wide.
        assert row["host"]["server_rss_mb"] > 0 and row["host"]["mem_available_mb"] > 0
        assert len(row["host"]["loadavg"]) == 3
    assert rows["i1"]["answer"] == "nope"  # the fake server's canned (synthetic) answer


def test_scrubbed_env_is_an_allowlist() -> None:
    env = sandbox.scrubbed_env(
        {
            "PATH": "/bin",
            "LANG": "C",
            "LC_ALL": "C.UTF-8",
            "TERM": "xterm",
            "TZ": "UTC",
            "NOISEFLOOR_MODELS": "/models",
            "HOME": "/home/someone",
            "GH_TOKEN": "t",
            "MY_API_KEY": "k",
            "HTTPS_PROXY": "p",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "DB_PASSWORD": "p",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.extraHeader",
            "GIT_CONFIG_VALUE_0": "Authorization: Bearer FAKE-NOT-A-TOKEN",
            "GIT_ASKPASS": "/usr/lib/git-core/fake-askpass",
            "DATABASE_URL": "postgres://app:FAKEPASS@db.invalid/app",
            "github_token": "fake",
            "npm_config__authToken": "fake",
            "SENDGRID_APIKEY": "fake",
            "SSH_AUTH_SOCK": "/run/agent.sock",
        },
        "/w",
    )
    assert env == {
        "PATH": "/bin",
        "LANG": "C",
        "LC_ALL": "C.UTF-8",
        "TERM": "xterm",
        "TZ": "UTC",
        "NOISEFLOOR_MODELS": "/models",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "NOISEFLOOR_SANDBOXED": "1",
        "HOME": "/w",
        "TMPDIR": "/tmp",
    }
    assert "HOME" not in sandbox.scrubbed_env({"HOME": "/home/someone"})


def test_command_line() -> None:
    cmd = sandbox.sandboxed(["echo", "hi"], "/w")
    start = cmd.index("unshare")
    assert cmd[start : start + 10] == [
        "unshare",
        "--user",
        "--map-root-user",
        "--pid",
        "--ipc",
        "--net",
        "--mount",
        "--fork",
        "--kill-child",  # the sandbox's init, and so every process in it, dies with unshare
        sys.executable,
    ]
    assert cmd[-4:] == ["/w", "--", "echo", "hi"]
    if start:  # setpriv found: unshare dies with the process that launched it
        assert cmd[1:4] == ["--pdeathsig", "KILL", "--"]  # unshare --fork blocks TERM


def test_parse_args_and_ro_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sandbox.parse_args(["/w", "--", "echo"]) == ("/w", [], ["echo"])
    assert sandbox.parse_args(["/w", "--ro", "/tmp/a", "--", "x", "y"]) == (
        "/w",
        ["/tmp/a"],
        ["x", "y"],
    )
    for bad in (
        ["/w", "echo"],
        ["--", "x"],
        ["/w", "--"],
        ["/w", "--rw", "/a", "--", "x"],
        ["/w", "--ro", "--", "x"],
    ):
        assert sandbox.parse_args(bad) is None
    cmd = sandbox.sandboxed(["echo"], "/w", ["/tmp/repo"])
    assert cmd[-5:] == ["/w", "--ro", "/tmp/repo", "--", "echo"]
    monkeypatch.setattr(sandbox.sys, "prefix", "/tmp/venv-x")
    assert "/tmp/venv-x" in sandbox.default_ro_paths()


def test_main_usage_and_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sandbox.main(["only-one-arg"]) == 2
    monkeypatch.setattr(sandbox, "available", lambda: False)
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.run(["true"], "/tmp/x")


def test_main_refuses_to_set_up_outside_a_new_pid_namespace(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def never(*args: object) -> None:
        pytest.fail("enter() ran in the test's own namespaces")

    monkeypatch.setattr(sandbox, "enter", never)
    assert sandbox.main(["/w", "--", "true"]) == 2
    assert "not PID 1" in capsys.readouterr().err


def test_drop_privileges_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    class FakeLibc:
        def prctl(self, option: object, arg: object, *rest: object) -> int:
            calls.append((getattr(option, "value", None), getattr(arg, "value", None)))
            assert all(getattr(r, "value", None) == 0 for r in rest)
            return -1 if calls[-1] == (sandbox.PR_SET_NO_NEW_PRIVS, 1) else 0

        def capset(self, *args: object) -> int:
            calls.append("capset")
            return 0

    monkeypatch.setattr(sandbox, "_libc", FakeLibc())
    monkeypatch.setattr(sandbox, "_last_cap", lambda: 3)
    with pytest.raises(OSError, match="prctl"):
        sandbox.drop_privileges()
    # Bounding set, then ambient set, then no_new_privs; the failure stops it before capset.
    assert calls == [(24, 0), (24, 1), (24, 2), (24, 3), (47, 4), (38, 1)]


def test_available_false_off_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox.sys, "platform", "darwin")
    assert sandbox.available() is False


@needs_ns
def test_a_killed_launcher_leaves_no_sandboxed_process(tmp_path: Path) -> None:
    tag = f"{4000 + os.getpid() % 1000}.{time.time_ns() % 10**6:06d}"  # a unique sleep length

    def alive() -> list[int]:
        found = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                args = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if tag.encode() in args and int(entry.name) != os.getpid():
                found.append(int(entry.name))
        return found

    script = tmp_path / "launch.py"
    script.write_text(
        "from noisefloor import sandbox\n"
        f"sandbox.run(['sleep', '{tag}'], {str(tmp_path / 'ws')!r})\n"
    )
    launcher = subprocess.Popen([sys.executable, str(script)])
    try:
        deadline = time.monotonic() + 30
        while not alive() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert alive(), "the sandboxed command never started"
        launcher.send_signal(signal.SIGKILL)
        launcher.wait(10)
        deadline = time.monotonic() + 10
        while alive() and time.monotonic() < deadline:
            time.sleep(0.1)
        left = alive()
    finally:
        for pid in alive():
            os.kill(pid, signal.SIGKILL)
        if launcher.poll() is None:
            launcher.kill()
    assert left == []
