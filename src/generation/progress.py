"""Visible progress in notebooks, with persisted stdout/stderr and cancellation."""
from contextlib import contextmanager
from pathlib import Path
import os
import queue
import signal
import subprocess
import threading
import time


@contextmanager
def heartbeat(label, interval=15):
    started = time.monotonic()
    stopped = threading.Event()
    def report():
        while not stopped.wait(interval):
            print(f"[{label}] still running: {time.monotonic()-started:.0f}s", flush=True)
    worker = threading.Thread(target=report, daemon=True)
    print(f"[{label}] started", flush=True)
    worker.start()
    try:
        yield
    finally:
        stopped.set()
        worker.join()
        print(f"[{label}] ended after {time.monotonic()-started:.1f}s", flush=True)


def stream_process(command, log_path, *, env=None, heartbeat_seconds=15, timeout_seconds=None):
    """Explicitly bridge child pipes to IPython; inherited stdout is not sufficient."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting process. Live log: {log_path}", flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                               start_new_session=os.name == 'posix')
    events = queue.Queue()
    def read():
        try:
            for line in process.stdout:
                events.put(line)
        finally:
            events.put(None)
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    started = time.monotonic()
    try:
        with log_path.open("a", encoding="utf-8") as log:
            while True:
                if timeout_seconds is not None and time.monotonic()-started > timeout_seconds:
                    raise subprocess.TimeoutExpired(command,timeout_seconds)
                try:
                    line = events.get(timeout=heartbeat_seconds)
                except queue.Empty:
                    line = f"[process active, waiting for output: {time.monotonic()-started:.0f}s]\n"
                if line is None:
                    break
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        if process.poll() is None:
            if os.name == 'posix':
                os.killpg(process.pid,signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == 'posix':
                    os.killpg(process.pid,signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
        raise
    finally:
        reader.join(timeout=2)
        process.stdout.close()
