# Security

## Reporting

Please report security problems privately to the repository owner through GitHub's private
vulnerability reporting for this repository (the Security tab, "Report a vulnerability"). Do not
open a public issue for a security problem. If that button is not shown, open an issue titled
"Security contact request" that contains no details, and the owner will arrange a private
channel.

Reports in scope include:

- a sandboxed run that, beyond the limits listed below, writes files outside its workspace,
  private `/tmp`, or private `/dev/shm`, reaches a network other than loopback, sees or signals
  a host process, or gains a capability;
- secrets in tracked files or in git history;
- unsafe parsing in the evalstats readers and adapters (CSV, JSON Lines, Inspect logs, Harbor
  output, SWE-bench results).

## How subject runs are isolated

### Local-model runs

Local-model subject runs (the minimal-agent and Inspect basic-agent harnesses) run in
`noisefloor.sandbox` (D-012, hardened by D-049), a Linux sandbox that `unshare` builds from
unprivileged user namespaces.

- Namespaces: new user, PID, IPC, network, and mount namespaces. The only network is loopback,
  for the model server that the run starts inside.
- Files: the run is chrooted into a read-only root that holds read-only, nosuid, nodev bind
  mounts of the host's top-level directories, submounts included, except `/run`, `/sys`, `/tmp`,
  `/proc`, and `/dev`. Its `/dev` holds only the devices `null`, `zero`, `full`, `random`,
  `urandom`, and `tty`, the `/dev/fd` links, and a private `/dev/shm`. Its `/proc` is a fresh
  procfs of its own PID namespace, read-only outside the per-process directories. Besides those
  device nodes and per-process entries, the run can write to the file system only in its
  workspace, a private `/tmp`, and the private `/dev/shm`.
- Processes: a minimal init is PID 1. The command runs in a new session, with no controlling
  terminal, standard input from `/dev/null`, empty bounding, ambient, inheritable, permitted,
  and effective capability sets, and no_new_privs. So it cannot remount the binds, leave the
  chroot, create namespaces, or gain privileges through setuid or file capabilities, and it
  sees and can signal only the processes of its own PID namespace. With `setpriv` installed
  (util-linux, like `unshare`), everything in the sandbox gets SIGKILL when the process that
  launched it dies.
- Environment: an allowlist (`PATH`, `LANG`, `LC_*`, `TERM`, `TZ`, and `NOISEFLOOR_*`), plus
  `HOME` (the workspace), `TMPDIR=/tmp`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`,
  and `NOISEFLOOR_SANDBOXED=1`. No other environment variable reaches the run, so tokens, API
  keys, proxies, `SSH_AUTH_SOCK`, cloud credentials, and git configuration or askpass helpers
  passed that way do not. The kernel keyring is another route (see Limits).
- Tools: the agents' tools are in-process mocks over an in-memory file system
  (`noisefloor.suite`). No model-generated code runs.

Where a sandbox can be built, `tests/test_sandbox.py` checks these properties in a real one,
including the escapes they close.

### Claude subject runs

Claude subject runs need the network to reach the model, so they run as host processes, not in
this sandbox (D-019), and only on a machine where the billing guard is clean.

- The Claude Code harness gets only Claude Code's file tools (Read, Glob, Grep, Write, Edit),
  under `--restricted`, `--strict-mcp-config`, and `--permission-mode dontAsk`, on mock files in
  a disposable workspace outside the repository. It has no shell, code-execution, web, or MCP
  tool. Keeping the file tools inside that workspace relies on Claude Code's own `--restricted`
  mode, which this project does not enforce.
- The minimal-agent harness makes tool-less single calls (`--tools ""`) and runs its mock tools
  in process.

There is no Docker path (D-010): no code here runs agents in Docker.

### Limits

- The sandbox confines file-system writes, not reads. Host top-level directories other than
  `/run`, `/sys`, `/tmp`, `/proc`, and `/dev` are bound read-only, so files that the launching
  user's uid may read stay readable inside, and Unix sockets and FIFOs under those directories
  stay reachable. Narrower binds wait for a pilot batch on the pinned llama-server build (D-049
  item 4).
- The kernel keyring is not isolated: nothing refuses `add_key`, `keyctl`, or `request_key`.
  The command keeps the session keyring of the process that launched it, so it can read, add,
  change, and remove the keys in it. It can also link into that keyring, and then read, any
  keyring that grants the launching user's uid the link permission, as that uid's user and
  user-session keyrings do, and `/proc/keys` lists the other keys that uid may view, with their
  descriptions. Where keyutils' `/sbin/request-key` is installed, `request_key` makes the
  kernel run it on the host, outside the sandbox. Launch runs from a session, and as a user,
  whose keyrings hold no secrets, preferably on a host without `/sbin/request-key`.
- What the command writes to its workspace stays on the host after the run (under
  `NOISEFLOOR_WORK`, by default `~/.cache/noisefloor/work`), owned by the launching user and with
  the mode bits the command set, setuid included. Keep that directory out of other users' reach.
- It needs unprivileged user namespaces, a fresh procfs (refused in some containers), and Linux
  5.12 or later (for `mount_setattr`). `noisefloor.sandbox.available()` builds a sandbox to
  check; where any part fails, `sandbox.run` refuses to run, or the sandbox stops before the
  command starts.
- It applies no seccomp filter and is not a boundary against kernel exploits. It limits no CPU,
  memory, or workspace disk use; only the private `/tmp` and `/dev/shm` have size caps.
- The Claude arm relies on Claude Code's own confinement, as described above.

## Credentials and scope

- No real credentials or real systems are used in any experiment. Secrets stay in environment
  variables and are never written to files, logs, artifacts, or command lines.
  `make secrets-scan` checks every tracked file and every blob in git history; it runs in CI,
  as part of `make ci`, and in the ship-check.
- The project measures evals. It does not build anything that helps an agent evade graders,
  monitors, or safety measures beyond what the measurement strictly requires.
