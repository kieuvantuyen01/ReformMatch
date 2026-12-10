"""Interrupt a timed phase without leaving a background provider call running."""
from contextlib import contextmanager
import signal
from time import monotonic


class PhaseTimeout(BaseException):
    # Provider adapters often catch Exception. A deadline must escape those
    # handlers immediately, including the ones in pinned baseline code.
    pass


@contextmanager
def deadline(seconds):
    if seconds <= 0:
        raise PhaseTimeout("phase_time_limit")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    started = monotonic()
    def expired(signum, frame):
        raise PhaseTimeout("phase_time_limit")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, previous_timer[0]) if previous_timer[0] else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, max(0.000001, previous_timer[0]-(monotonic()-started)),
                             previous_timer[1])
