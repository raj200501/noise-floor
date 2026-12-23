"""OS sandbox for subject runs (Linux user, PID, IPC, network, and mount namespaces).

``sandboxed(cmd, workspace)`` returns a command line that runs ``cmd`` inside new user,
PID, IPC, network, and mount namespaces created by ``unshare``. There :func:`main` (run
as ``python -m noisefloor.sandbox``) first calls :func:`enter`, which:

1. brings up the loopback interface (the only network: no route outside);
2. builds a new root on a tmpfs inside the workspace from read-only, nosuid, nodev bind
   mounts of the host's top-level directories, their submounts included (not ``/run``,
   ``/sys``, ``/tmp``, ``/proc``, or ``/dev``); a writable bind of ``workspace``; a fresh
   private ``/tmp`` (with read-only binds of the checkout and its venv when they live
   under the host's /tmp); a minimal ``/dev`` (``null``, ``zero``, ``full``, ``random``,
   ``urandom``, ``tty``, and a private ``/dev/shm``); and a fresh procfs of the new PID
   namespace, read-only except the per-process directories; then makes that root
   read-only and ``chroot``s into it.

:func:`main` then stays as the namespace's init (PID 1) through :func:`init`: it forks
the command, which starts a new session (so it has no controlling terminal), drops every
capability and sets no_new_privs (:func:`drop_privileges`), and execs. The init reaps
every process, orphans included, until the command exits, and returns its exit status.
When the init exits, or is killed with the process that launched the sandbox, the kernel
kills every process left in the namespace.

So, besides those device nodes and the /proc entries of its own processes, the command
can write to the file system only in ``workspace``, its private ``/tmp``, and
``/dev/shm``; it cannot remount the read-only binds, leave the chroot, or create
namespaces; it sees, and can signal, only processes of its own PID namespace; and its
only network is loopback. Its environment is an allowlist (:func:`scrubbed_env`), with
``GIT_CONFIG_NOSYSTEM=1`` and ``GIT_CONFIG_GLOBAL=/dev/null``.

Limits:

- The host's top-level directories other than ``/run``, ``/sys``, ``/tmp``, ``/proc``,
  and ``/dev`` stay readable through the read-only binds, so files that the launching
  user's uid may read, and Unix sockets and FIFOs under those directories, stay reachable.
- The kernel keyring is not isolated: nothing refuses ``add_key``, ``keyctl``, or
  ``request_key``. The command keeps the session keyring of the process that launched
  it, so it can read, add, change, and remove the keys in it. It can link into that
  keyring, and then read, any keyring that grants the launching uid the link permission,
  as that uid's user and user-session keyrings do. Where ``/sbin/request-key`` is
  installed, ``request_key`` makes the kernel run it on the host, outside the sandbox.
- The sandbox is no boundary against a kernel exploit.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

MS_RDONLY = 1
MS_NOSUID = 2
MS_NODEV = 4
MS_NOEXEC = 8
MS_REMOUNT = 32
MS_BIND = 4096
MS_REC = 16384
MS_PRIVATE = 1 << 18
SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 1
SKIP_TOP = {"tmp", "proc", "dev", "sys", "run", "old_root", "lost+found"}
DEV_NODES = ("null", "zero", "full", "random", "urandom", "tty")
ENV_KEEP = frozenset({"PATH", "LANG", "TERM", "TZ"})
ENV_KEEP_PREFIXES = ("LC_", "NOISEFLOOR_")
PR_CAPBSET_DROP = 24
PR_SET_NO_NEW_PRIVS = 38
PR_CAP_AMBIENT = 47
PR_CAP_AMBIENT_CLEAR_ALL = 4
CAP_VERSION_3 = 0x20080522  # _LINUX_CAPABILITY_VERSION_3: two 32-bit words per set
# mount_setattr(2), Linux 5.12+: the same number on x86_64, aarch64, and the other
# architectures with the unified syscall table (alpha and MIPS differ)
SYS_MOUNT_SETATTR = 442
AT_FDCWD = -100
AT_RECURSIVE = 0x8000
MOUNT_ATTR_RDONLY = 0x1
MOUNT_ATTR_NOSUID = 0x2
MOUNT_ATTR_NODEV = 0x4


class SandboxUnavailableError(RuntimeError):
    """Raised when this OS cannot provide the namespace sandbox."""


def scrubbed_env(
    base: Mapping[str, str] | None = None, workspace: str | None = None
) -> dict[str, str]:
    """The sandboxed command's environment: an allowlist of ``base`` (default: os.environ).

    Keeps only ``PATH``, ``LANG``, ``LC_*``, ``TERM``, ``TZ``, and the ``NOISEFLOOR_*``
    variables of ``base``. Everything else is dropped, so tokens, API keys, proxies,
    ``SSH_AUTH_SOCK``, cloud credentials, git configuration passed through the environment
    (``GIT_CONFIG_COUNT``, ``GIT_CONFIG_KEY_*``, ``GIT_CONFIG_VALUE_*``), askpass helpers,
    and URLs with passwords never reach the command through its environment, whatever
    their names (the kernel keyring is another route; see the module's limits). Sets
    ``GIT_CONFIG_NOSYSTEM=1``, ``GIT_CONFIG_GLOBAL=/dev/null``, ``NOISEFLOOR_SANDBOXED=1``,
    and, given a workspace, ``HOME`` (the workspace) and ``TMPDIR`` (the private /tmp).
    """
    source = os.environ if base is None else base
    env = {k: v for k, v in source.items() if k in ENV_KEEP or k.startswith(ENV_KEEP_PREFIXES)}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["NOISEFLOOR_SANDBOXED"] = "1"
    if workspace is not None:
        env["HOME"] = workspace
        env["TMPDIR"] = "/tmp"
    return env


def available() -> bool:
    """True if the sandbox works here: ``true`` runs in it and exits 0.

    The probe builds the whole sandbox, so it fails where unprivileged user, PID, IPC,
    network, or mount namespaces, a fresh procfs (refused in some containers whose /proc
    is partly masked), or mount_setattr (Linux 5.12+) are missing, and nothing runs.
    """
    if sys.platform != "linux" or shutil.which("unshare") is None:
        return False
    with tempfile.TemporaryDirectory(prefix="nf-sandbox-probe-") as probe_ws:
        try:
            probe = subprocess.run(
                sandboxed(["true"], probe_ws, default_ro_paths()),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                env=scrubbed_env({"PATH": "/usr/bin:/bin"}, probe_ws),
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    return probe.returncode == 0


def default_ro_paths() -> list[str]:
    """Paths under /tmp that the sandboxed command needs to read (this checkout, its venv)."""
    repo = str(Path(__file__).resolve().parents[2])
    return sorted({p for p in (repo, sys.prefix) if p.startswith("/tmp/")})


def sandboxed(cmd: Sequence[str], workspace: str | Path, ro_paths: Sequence[str] = ()) -> list[str]:
    """Command line that runs ``cmd`` in the sandbox with ``workspace`` writable.

    ``ro_paths`` under /tmp are bound read-only into the sandbox's private /tmp.
    """
    ws = str(Path(workspace).resolve())
    ro_args = [arg for path in ro_paths for arg in ("--ro", str(path))]
    # The sandbox dies with the process that launched it: unshare gets SIGKILL when its
    # parent dies (setpriv, where available; ``unshare --fork`` blocks SIGINT and SIGTERM,
    # so a TERM would stay pending), and --kill-child then sends SIGKILL to the sandbox's
    # init (PID 1 of the new PID namespace), whose death makes the kernel kill every
    # process left in the namespace, so a killed orchestrator leaves no runner behind.
    setpriv = shutil.which("setpriv")
    prefix = [setpriv, "--pdeathsig", "KILL", "--"] if setpriv else []
    return [
        *prefix,
        "unshare",
        "--user",
        "--map-root-user",
        "--pid",
        "--ipc",
        "--net",
        "--mount",
        "--fork",
        "--kill-child",
        sys.executable,
        "-m",
        "noisefloor.sandbox",
        ws,
        *ro_args,
        "--",
        *cmd,
    ]


def run(
    cmd: Sequence[str],
    workspace: str | Path,
    *,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` in the sandbox and capture its output.

    Its standard input is /dev/null, so it never reads the launcher's (a terminal included).
    """
    if not available():
        raise SandboxUnavailableError(
            "the sandbox cannot be built here (user, PID, IPC, network, and mount "
            "namespaces, a fresh procfs, and mount_setattr are needed)"
        )
    ws = Path(workspace).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        sandboxed(cmd, ws, default_ro_paths()),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=scrubbed_env(env, str(ws)),
        check=False,
    )


_libc = ctypes.CDLL(None, use_errno=True)


def _check(rc: int, what: str) -> None:
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{what}: {os.strerror(err)}")


def _mount(
    src: str | None, dst: str, fstype: str | None, flags: int, data: str | None = None
) -> None:
    rc = _libc.mount(
        src.encode() if src else None,
        dst.encode(),
        fstype.encode() if fstype else None,
        flags,
        data.encode() if data else None,
    )
    _check(rc, f"mount {dst}")


def _read_only_tree(path: str) -> None:
    """Make the mount at ``path`` and every mount below it read-only, nosuid, and nodev."""
    attr = (ctypes.c_uint64 * 4)(MOUNT_ATTR_RDONLY | MOUNT_ATTR_NOSUID | MOUNT_ATTR_NODEV)
    rc = _libc.syscall(
        ctypes.c_long(SYS_MOUNT_SETATTR),
        ctypes.c_int(AT_FDCWD),
        path.encode(),
        ctypes.c_uint(AT_RECURSIVE),
        attr,
        ctypes.c_size_t(ctypes.sizeof(attr)),
    )
    _check(rc, f"mount_setattr {path}")


def _loopback_up() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        req = struct.pack("16sH14s", b"lo", 0, b"\0" * 14)
        flags = struct.unpack("16sH14s", fcntl.ioctl(sock, SIOCGIFFLAGS, req))[1]
        fcntl.ioctl(sock, SIOCSIFFLAGS, struct.pack("16sH14s", b"lo", flags | IFF_UP, b"\0" * 14))


def _bind_ro(src: str, dst: str) -> None:
    _mount(src, dst, None, MS_BIND | MS_REC)
    _read_only_tree(dst)


def _fresh_proc(proc: str) -> None:
    """A procfs of the new PID namespace, read-only except the per-process directories.

    Procfs checks only the uid for many writable entries (``/proc/sys`` among them), so
    when the launching user is root, a process with no capability could still write them.
    Every top-level entry that is not a process directory or a symlink into one is
    therefore bound read-only over itself (bubblewrap covers a subset the same way).
    """
    _mount("proc", proc, "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    for name in sorted(os.listdir(proc)):
        path = f"{proc}/{name}"
        if not name.isdigit() and not os.path.islink(path):
            _bind_ro(path, path)


def _minimal_dev(dev: str) -> None:
    """A fresh /dev: a few character devices, the /dev/fd links, and a private /dev/shm."""
    _mount("tmpfs", dev, "tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC, "size=64k,mode=755")
    for name in DEV_NODES:
        src = f"/dev/{name}"
        if os.path.exists(src) and stat.S_ISCHR(os.stat(src).st_mode):
            node = f"{dev}/{name}"
            os.close(os.open(node, os.O_CREAT | os.O_WRONLY, 0o644))
            _mount(src, node, None, MS_BIND)
    os.symlink("/proc/self/fd", f"{dev}/fd")
    for fd, name in enumerate(("stdin", "stdout", "stderr")):
        os.symlink(f"/proc/self/fd/{fd}", f"{dev}/{name}")
    os.mkdir(f"{dev}/shm")
    _mount("tmpfs", f"{dev}/shm", "tmpfs", MS_NOSUID | MS_NODEV, "size=256m,mode=1777")
    _mount(None, dev, None, MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC)


def enter(workspace: str, ro_paths: Sequence[str] = ()) -> None:
    """Set up the sandbox inside fresh namespaces (call only as namespace root and PID 1).

    The new root is assembled on a tmpfs inside the workspace, so the host's /tmp is
    never written; the sandbox gets its own empty /tmp.
    """
    _loopback_up()
    _mount(None, "/", None, MS_REC | MS_PRIVATE)
    root = f"{workspace}/.nf-root"
    os.makedirs(root, exist_ok=True)
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "size=16m")
    for name in sorted(os.listdir("/")):
        src = f"/{name}"
        dst = f"{root}/{name}"
        if name in SKIP_TOP:
            if name in ("tmp", "proc", "dev"):
                os.mkdir(dst)
            continue
        if os.path.islink(src):
            os.symlink(os.readlink(src), dst)
        elif os.path.isdir(src):
            os.mkdir(dst)
            _bind_ro(src, dst)
    _fresh_proc(f"{root}/proc")
    _minimal_dev(f"{root}/dev")
    _mount("tmpfs", f"{root}/tmp", "tmpfs", MS_NOSUID | MS_NODEV, "size=1g")
    for path in ro_paths:
        if path.startswith("/tmp/") and os.path.isdir(path):
            os.makedirs(f"{root}{path}", exist_ok=True)
            _bind_ro(path, f"{root}{path}")
    inner_ws = f"{root}{workspace}"
    if not os.path.isdir(inner_ws):
        os.makedirs(inner_ws)
    _mount(workspace, inner_ws, None, MS_BIND)
    _mount(None, root, None, MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV)
    os.chroot(root)
    os.chdir(workspace)


def _prctl(option: int, arg: int) -> None:
    zero = ctypes.c_ulong(0)
    _check(_libc.prctl(ctypes.c_int(option), ctypes.c_ulong(arg), zero, zero, zero), "prctl")


def _last_cap() -> int:
    return int(Path("/proc/sys/kernel/cap_last_cap").read_text())


def drop_privileges() -> None:
    """Drop every capability and set no_new_privs (call in the command, just before exec).

    Empties the bounding set (every capability up to ``/proc/sys/kernel/cap_last_cap``)
    and the ambient set, sets no_new_privs, and then empties the inheritable, permitted,
    and effective sets. The exec'd command, and everything it starts, then holds no
    capability and cannot gain one (setuid and file capabilities included), so it cannot
    undo the mounts or the chroot. Raises OSError if any step fails.
    """
    for cap in range(_last_cap() + 1):
        _prctl(PR_CAPBSET_DROP, cap)
    _prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL)
    _prctl(PR_SET_NO_NEW_PRIVS, 1)
    header = (ctypes.c_uint32 * 2)(CAP_VERSION_3, 0)  # version; pid 0 is this thread
    sets = (ctypes.c_uint32 * 6)()  # effective, permitted, inheritable: all empty
    _check(_libc.capset(header, sets), "capset")


def init(cmd: Sequence[str]) -> int:
    """Run ``cmd`` as the init's child, without capabilities; reap until it exits.

    The child starts a new session, calls :func:`drop_privileges`, and execs ``cmd`` (exit
    127 if either fails). This process, PID 1 of the namespace, reaps every child, orphans
    included, until ``cmd`` exits, and returns its exit status (128 plus the signal number
    when a signal ended it).
    """
    # PID 1 of a PID namespace ignores every signal it has no handler for, so without
    # Python's SIGINT handler only SIGKILL from outside the namespace stops the init.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    child = os.fork()
    if child == 0:
        try:
            os.setsid()
            drop_privileges()
            os.execvp(cmd[0], list(cmd))
        except OSError as exc:
            print(f"noisefloor.sandbox: cannot start {cmd[0]}: {exc}", file=sys.stderr, flush=True)
        finally:
            os._exit(127)
    while True:
        pid, status = os.wait()
        if pid == child:
            code = os.waitstatus_to_exitcode(status)
            return code if code >= 0 else 128 - code


def parse_args(args: Sequence[str]) -> tuple[str, list[str], list[str]] | None:
    """Split ``WS [--ro PATH]... -- CMD...`` into (workspace, ro paths, command)."""
    if "--" not in args:
        return None
    sep = list(args).index("--")
    head, cmd = list(args[:sep]), list(args[sep + 1 :])
    if not head or not cmd:
        return None
    workspace, rest = head[0], head[1:]
    if len(rest) % 2 or any(flag != "--ro" for flag in rest[::2]):
        return None
    return workspace, rest[1::2], cmd


def main(argv: list[str] | None = None) -> int:
    """Entry point inside the namespaces: ``python -m noisefloor.sandbox WS [--ro P] -- cmd``.

    Refuses to run unless it is PID 1, as it is when :func:`sandboxed` starts it in a new
    PID namespace, so that running the module by mistake from an ordinary process does not
    make its mounts in that process's namespaces.
    """
    parsed = parse_args(sys.argv[1:] if argv is None else argv)
    if parsed is None:
        print(
            "usage: python -m noisefloor.sandbox WORKSPACE [--ro PATH]... -- CMD ...",
            file=sys.stderr,
        )
        return 2
    if os.getpid() != 1:
        print(
            "noisefloor.sandbox: not PID 1 of a new PID namespace; start it through "
            "noisefloor.sandbox.sandboxed()",
            file=sys.stderr,
        )
        return 2
    workspace, ro_paths, cmd = parsed
    enter(workspace, ro_paths)
    return init(cmd)


if __name__ == "__main__":
    sys.exit(main())
