"""What each model call and tool run really cost: tokens and seconds.

The colony's "energy" is not GPU cost. The thinker, the synthesizer and every
decide() token are free in it, so it cannot say where a run's time went or
bound it. This records the real numbers per kind of call. They are written to
the bench row and the log, and nothing reads them back: a clock that steered a
run would make the same seed give different runs.

    with usage.call("judge"):          # times it; a call inside is not counted twice
        out = model.generate(...)
        usage.tokens(prompt_len, new_len)
"""
import time
from contextlib import contextmanager


class Usage:
    """Totals per kind for one run."""

    def __init__(self):
        self.kinds = {}
        self._open = []            # [kind, seconds spent in calls nested inside]

    def _row(self, kind):
        return self.kinds.setdefault(kind, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "seconds": 0.0})

    @contextmanager
    def call(self, kind):
        self._open.append([kind, 0.0])
        start = time.perf_counter()
        try:
            yield
        finally:
            took = time.perf_counter() - start
            _, nested = self._open.pop()
            row = self._row(kind)
            row["calls"] += 1
            row["seconds"] += max(0.0, took - nested)
            if self._open:
                self._open[-1][1] += took

    def tokens(self, n_in, n_out):
        """Tokens read and written by the call now open."""
        row = self._row(self._open[-1][0] if self._open else "other")
        row["tokens_in"] += int(n_in)
        row["tokens_out"] += int(n_out)

    def summary(self):
        return {k: dict(v, seconds=round(v["seconds"], 2)) for k, v in sorted(self.kinds.items())}

    def table(self):
        rows = sorted(self.summary().items(), key=lambda kv: -kv[1]["seconds"])
        lines = ["  REAL COST (tokens and seconds; energy does not see most of this)",
                 f"    {'kind':<12}{'calls':>7}{'tokens in':>12}{'tokens out':>12}{'seconds':>10}"]
        lines += [f"    {k:<12}{r['calls']:>7}{r['tokens_in']:>12}{r['tokens_out']:>12}{r['seconds']:>10.1f}"
                  for k, r in rows]
        return "\n".join(lines)


_current = Usage()


def start_run() -> Usage:
    """A fresh set of totals; the calls below go to it until the next run."""
    global _current
    _current = Usage()
    return _current


def call(kind):
    return _current.call(kind)


def tokens(n_in, n_out):
    _current.tokens(n_in, n_out)
