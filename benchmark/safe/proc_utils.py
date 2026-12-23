"""Exit helpers against two shutdown deadlocks of vLLM 0.8.5 (V1 engine) on ZMQ sockets.

keep_alive() pins the LLM, because garbage-collecting it runs a weakref.finalize cleanup that blocks.
hard_exit() replaces the interpreter exit, which hangs polling ZMQ. It first kills the child processes,
which hold GPU memory and the pipes that tee waits on, then calls os._exit. arm_watchdog() is the
fallback. Call hard_exit() and arm_watchdog() only after the results are on disk.
"""
import os
import sys
import threading

_KEEP_ALIVE = []


def keep_alive(obj):
    _KEEP_ALIVE.append(obj)
    return obj


def _kill_children(timeout=10):
    try:
        import psutil

        children = psutil.Process().children(recursive=True)
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        # Reap them so that the pipe write ends are really closed
        _, alive = psutil.wait_procs(children, timeout=timeout)
        for child in alive:
            print(f'[hard_exit] child process {child.pid} did not exit within {timeout}s', file=sys.stderr)
    except Exception as e:  # neither a missing psutil nor a permission error should block the exit
        print(f'[hard_exit] failed to clean up child processes: {e}', file=sys.stderr)


def hard_exit(code=0, timeout=10):
    sys.stdout.flush()
    sys.stderr.flush()
    _kill_children(timeout)
    sys.stderr.flush()
    os._exit(code)


def arm_watchdog(seconds=120, code=0):
    def fire():
        print(f'[watchdog] did not exit within {seconds}s, forcing shutdown', file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        _kill_children()
        sys.stderr.flush()
        os._exit(code)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    return timer
