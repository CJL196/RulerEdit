"""Linux namespace-isolated, task-local Python/Bash execution."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import selectors
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path


# Python virtual environment used inside the sandbox; create it with scripts/setup_sandbox.sh.
RUNTIME = Path(os.environ.get("RULER_AGENT_SANDBOX") or Path(__file__).resolve().parents[2] / "sandbox-runtime")
MAX_FILE = 4 * 1024 * 1024
MAX_TOTAL = 32 * 1024 * 1024
MAX_FILES = 256
MAX_OUTPUT = 65536


class Workspace:
    def __init__(self, run: Path):
        self.root = run.resolve()
        self.work = self.root / "workspace"
        self.inputs = self.root / "workspace-inputs"
        self.audit = self.root / "workspace-audit"
        for directory in (self.work, self.inputs, self.audit):
            directory.mkdir(exist_ok=True)
            if directory.is_symlink():
                raise ValueError("Workspace directories must not be symlinks")

    def prepare_inputs(self, task, state, frame):
        for name, payload in (("task.json", task), ("state.json", state), ("frame.json", frame)):
            path = self.inputs / name
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        for source, target in (("source.png", "source.png"), ("input_prediction.npz", "prediction.npz")):
            if not (self.inputs / target).exists():
                shutil.copyfile(self.root / source, self.inputs / target)

    @staticmethod
    def policy():
        packages = {}
        for directory in RUNTIME.glob("lib/python*/site-packages"):
            packages.update({dist.metadata["Name"]: dist.version
                             for dist in importlib.metadata.distributions(path=[str(directory)])})
        return {
            "isolation": "bubblewrap mount/PID/network namespaces, cleared environment, capabilities dropped",
            "writable_mount": "/work", "readonly_inputs": "/inputs", "network": "disabled",
            "packages": packages, "max_wall_seconds": 60, "cpu_seconds_per_process": 65,
            "address_space_bytes_per_process": 1610612736, "file_bytes": MAX_FILE,
            "workspace_bytes_monitored": MAX_TOTAL, "workspace_entries": MAX_FILES,
            "output_bytes_per_stream": MAX_OUTPUT,
            "limitations": "No aggregate cgroup memory cap or hard filesystem quota; not a multi-tenant VM",
        }

    @staticmethod
    def relative(path):
        if not isinstance(path, str) or not path or len(path) > 240:
            raise ValueError("Expected a workspace-relative path")
        value = Path(path)
        if value.is_absolute() or ".." in value.parts or "\x00" in path:
            raise ValueError("Paths must stay relative to /work")
        return value.as_posix()

    def inventory(self):
        rows, total, count = {}, 0, 0
        for directory, dirs, files in os.walk(self.work, followlinks=False):
            count += len(dirs) + len(files)
            if count > MAX_FILES:
                raise ValueError("Workspace contains too many entries")
            for name in [*dirs, *files]:
                path = Path(directory) / name
                info = path.lstat()
                relative = path.relative_to(self.work).as_posix()
                if stat.S_ISLNK(info.st_mode):
                    rows[relative] = {"type": "symlink", "target": os.readlink(path)}
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    if info.st_size > MAX_FILE or total > MAX_TOTAL:
                        raise ValueError("Workspace file/total size budget exceeded")
                    rows[relative] = {"type": "file", "bytes": info.st_size}
                elif not stat.S_ISDIR(info.st_mode):
                    raise ValueError("Only regular files, folders and symlinks are allowed")
        return rows

    def snapshot(self, target):
        rows = self.inventory()
        target.mkdir(parents=True, exist_ok=False)
        for name, record in rows.items():
            if record["type"] != "file":
                continue
            source = self.work / name
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            # No sandbox process is live while copying; never follow symlinks.
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Not a regular workspace file")
                data = stream.read(MAX_FILE + 1)
            if len(data) > MAX_FILE:
                raise ValueError("Workspace file changed beyond size budget")
            destination.write_bytes(data)
            record["sha256"] = hashlib.sha256(data).hexdigest()
        return rows

    def command(self, argv):
        if not shutil.which("bwrap") or not shutil.which("prlimit"):
            raise ValueError("bwrap and prlimit are required; refusing unsandboxed execution")
        if not (RUNTIME / "bin/python").exists():
            raise ValueError("Create the isolated sandbox-runtime first")
        bwrap = [
            "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv",
        ]
        for path in ("/usr/bin", "/usr/lib", "/lib", "/lib64"):
            if Path(path).exists():
                bwrap.extend(["--ro-bind", path, path])
        bwrap.extend([
            "--symlink", "usr/bin", "/bin",
            "--ro-bind", str(RUNTIME.resolve()), "/runtime",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", str(self.work), "/work",
            "--ro-bind", str(self.inputs), "/inputs",
            "--chdir", "/work",
        ])
        for key, value in {
            "PATH": "/runtime/bin:/usr/bin:/bin", "HOME": "/work", "TMPDIR": "/tmp",
            "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        }.items():
            bwrap.extend(["--setenv", key, value])
        return [*bwrap, "--", "/usr/bin/prlimit", "--as=1610612736", "--cpu=65",
                f"--fsize={MAX_FILE}", "--nofile=128", "--nproc=256", "--", *argv]

    def execute(self, argv, timeout, call_id):
        timeout = float(timeout)
        if not 0 < timeout <= 60:
            raise ValueError("Timeout must be in (0,60] seconds")
        record_dir = self.audit / f"{call_id:06d}"
        record_dir.mkdir(exist_ok=False)
        before = self.snapshot(record_dir / "before")
        output = {"stdout": bytearray(), "stderr": bytearray()}
        truncated = {"stdout": False, "stderr": False}
        started = time.monotonic()
        stop_reason = None
        process = subprocess.Popen(
            self.command(argv), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, start_new_session=True,
        )
        try:
            with selectors.DefaultSelector() as selector:
                for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ, name)
                while process.poll() is None or selector.get_map():
                    if process.poll() is None and time.monotonic()-started > timeout:
                        stop_reason = "timeout"
                    if process.poll() is None and not stop_reason:
                        try:
                            self.inventory()
                        except (OSError, ValueError):
                            stop_reason = "workspace_budget_or_unsafe_file"
                    if stop_reason and process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    for key, _ in selector.select(.05):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        name = key.data
                        remaining = MAX_OUTPUT-len(output[name])
                        output[name].extend(chunk[:remaining])
                        truncated[name] |= len(chunk) > remaining
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            process.stdout.close()
            process.stderr.close()
        try:
            after = self.snapshot(record_dir / "after")
        except (OSError, ValueError) as error:
            # Stop the agent instead of silently accepting a workspace beyond budget.
            raise RuntimeError("Workspace audit failed after execution; inspect retained workspace") from error
        changed = [{"path": name, "before": before.get(name), "after": after.get(name)}
                   for name in sorted(set(before) | set(after)) if before.get(name) != after.get(name)]
        result = {
            "exit_code": process.returncode, "stop_reason": stop_reason,
            "stdout": output["stdout"].decode("utf-8", errors="replace"),
            "stderr": output["stderr"].decode("utf-8", errors="replace"),
            "truncated": truncated, "elapsed_sec": time.monotonic()-started,
            "changed_files": changed, "audit": record_dir.relative_to(self.root).as_posix(),
            "execution_ok": process.returncode == 0 and stop_reason is None,
        }
        for name in ("stdout", "stderr"):
            (record_dir / f"{name}.txt").write_text(result[name])
        (record_dir / "result.json").write_text(json.dumps(result, indent=2))
        return result

    def call(self, name, args, call_id):
        if name == "run_bash":
            return self.execute(["/bin/bash", "--noprofile", "--norc", "-c", args["command"]],
                                args.get("timeout_seconds", 30), call_id)
        if name == "run_python":
            path = self.relative(args["path"])
            return self.execute(["/runtime/bin/python", path, *args.get("args", [])],
                                args.get("timeout_seconds", 30), call_id)
        if name == "list_files":
            return {"files": self.inventory(), "root": "/work"}
        path = self.relative(args["path"])
        # File operations also run inside the mount namespace, so crafted symlinks
        # cannot redirect reads or writes to host files.
        if name == "write_file":
            program = (
                "import sys; from pathlib import Path; p=Path(sys.argv[1]); "
                "p.parent.mkdir(parents=True,exist_ok=True); "
                "p.write_text(sys.argv[2],encoding='utf-8'); print('wrote',p)"
            )
            return self.execute(["/usr/bin/python3", "-c", program, path, args["content"]], 5, call_id)
        if name == "read_file":
            program = (
                "import sys; from pathlib import Path; "
                "print(Path(sys.argv[1]).read_text(encoding='utf-8'),end='')"
            )
            return self.execute(["/usr/bin/python3", "-c", program, path], 5, call_id)
        raise ValueError(f"Unknown workspace tool {name}")
