from docuvision.core.ratelimit import FailureLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_blocks_after_max_failures_and_unblocks_after_window() -> None:
    clock = FakeClock()
    limiter = FailureLimiter(max_failures=3, window_seconds=60, clock=clock)

    for _ in range(2):
        limiter.record_failure("k")
    assert limiter.retry_after("k") == 0

    limiter.record_failure("k")
    assert 1 <= limiter.retry_after("k") <= 61

    clock.now += 61
    assert limiter.retry_after("k") == 0


def test_keys_are_independent_and_reset_clears() -> None:
    limiter = FailureLimiter(max_failures=1, window_seconds=60, clock=FakeClock())

    limiter.record_failure("a")
    assert limiter.retry_after("a") > 0
    assert limiter.retry_after("b") == 0

    limiter.reset("a")
    assert limiter.retry_after("a") == 0
