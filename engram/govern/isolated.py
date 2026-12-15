"""Isolated candidate runner for untrusted code verification (stdlib only, no network, no subprocesses).

On macOS: kernel-enforced `libsandbox.dylib` profile (deny default; read-only system libs and `cwd` only).
On Linux: RLIMIT caps + isolated `-B -S -I` Python + `sys.addaudithook` blocking filesystem access outside
`cwd`/stdlib/temp, network sockets, and child process creation.
Other platforms fail closed.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile


def _limits() -> None:
    caps = [
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 67108864),
        (resource.RLIMIT_CPU, 6),
    ]
    if sys.platform.startswith("linux"):
        caps.append((resource.RLIMIT_AS, 1024 * 1024 * 1024))
    for kind, limit in caps:
        try:
            resource.setrlimit(kind, (limit, limit))
        except (ValueError, OSError):
            pass


_DARWIN_BOOTSTRAP = """
import ctypes, sys
lib = ctypes.CDLL('/usr/lib/libsandbox.dylib')
error = ctypes.c_char_p()
if lib.sandbox_init(sys.argv[1].encode(), 0, ctypes.byref(error)):
    sys.exit('sandbox-exec: ' + str(error.value))
path = sys.argv[2]
source = sys.argv[3] if path == '-c' else open(path, encoding='utf-8').read()
sys.argv = [path]
exec(compile(source, path, 'exec'), {'__name__': '__main__', '__file__': path})
"""

_LINUX_BOOTSTRAP = """
import json, os, sys
allowed_roots = [os.path.realpath(p) for p in json.loads(sys.argv[1])]
path = sys.argv[2]
source = sys.argv[3] if path == '-c' else open(path, encoding='utf-8').read()

def _in_allowed(p):
    try:
        rp = os.path.realpath(os.fsdecode(p))
    except Exception:
        return False
    if rp in ('/dev/null', '/dev/urandom'):
        return True
    return any(rp == r or rp.startswith(r + os.sep) for r in allowed_roots)

def _hook(event, args):
    if event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.fork', 'os.exec', 'os.spawn'):
        raise PermissionError(f'sandbox blocked {event}')
    if event.startswith('socket.'):
        raise PermissionError(f'sandbox blocked {event}')
    if event == 'open':
        target, mode = args[0], (args[1] if len(args) > 1 else 'r')
        if isinstance(target, int):
            return
        if any(m in str(mode) for m in ('w', 'a', 'x', '+')):
            rp = os.path.realpath(os.fsdecode(target))
            cwd_root = allowed_roots[0]
            if not (rp == cwd_root or rp.startswith(cwd_root + os.sep)):
                raise PermissionError(f'sandbox blocked write: {target}')
        elif not _in_allowed(target):
            raise PermissionError(f'sandbox blocked read: {target}')

sys.addaudithook(_hook)
sys.argv = [path]
exec(compile(source, path, 'exec'), {'__name__': '__main__', '__file__': path})
"""


def run(argv: list[str], stdin: str, timeout: float, cwd: str) -> tuple[int, str, str, bool]:
    exe = os.path.realpath(argv[0])
    real_cwd = os.path.realpath(cwd)
    if sys.platform == "darwin":
        paths = [
            "/System",
            "/usr/lib",
            "/usr/share",
            "/Library/Apple",
            "/opt/homebrew/Cellar",
            "/opt/homebrew/opt",
            os.path.realpath(sys.base_prefix),
            real_cwd,
        ]
        reads = " ".join(f"(subpath {json.dumps(p)})" for p in paths)
        profile = (
            '(version 1)(deny default)(allow sysctl-read)(allow file-read-metadata)'
            '(allow mach-lookup (global-name "com.apple.system.logger")'
            ' (global-name "com.apple.system.notification_center")'
            ' (global-name "com.apple.logd"))'
            '(allow process-info* (target self))(allow signal (target self))'
            '(allow file-read* (subpath "/private/var/db/dyld") (subpath "/private/var/db/timezone") (subpath "/dev/fd"))'
            f'(allow process-exec (literal {json.dumps(exe)}))'
            f'(allow file-read* file-map-executable {reads}'
            f' (literal {json.dumps(exe)}) (literal "/dev/null") (literal "/dev/urandom"))'
        )
        cmd = [exe, "-B", "-S", "-I", "-c", _DARWIN_BOOTSTRAP, profile, *argv[2:]]
    elif sys.platform.startswith("linux"):
        allowed = [
            real_cwd,
            os.path.realpath(sys.base_prefix),
            os.path.realpath(sys.prefix),
            "/usr/lib",
            "/lib",
        ]
        cmd = [exe, "-B", "-S", "-I", "-c", _LINUX_BOOTSTRAP, json.dumps(allowed), *argv[2:]]
    else:
        raise RuntimeError(f"unsupported platform for isolated execution: {sys.platform}")

    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            p = subprocess.run(
                cmd,
                input=stdin.encode(),
                stdout=out,
                stderr=err,
                timeout=timeout,
                cwd=cwd,
                env={"HOME": cwd, "LC_ALL": "C"},
                preexec_fn=_limits,
            )
        except subprocess.TimeoutExpired:
            return -9, "", "", True
        out.seek(0)
        err.seek(0)
        se = err.read().decode(errors="replace")
        if "sandbox-exec:" in se or "Fatal Python error:" in se:
            raise RuntimeError(se[-500:])
        return p.returncode, out.read().decode(errors="replace"), se, False
