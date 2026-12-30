"""Run slow API work on several cases at once. The token limit is still shared by all of them."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

MAX_FAILURES = 3        # stop after this many failed cases in a row


def run_all(work, items, workers: int = 1, max_failures: int = MAX_FAILURES):
    """Yield (item, result, error) as each item finishes. `error` is None when it worked.

    After `max_failures` errors in a row nothing new is started, but work already running is kept.
    """
    waiting, running, failures = list(items), {}, 0
    with ThreadPoolExecutor(workers) as pool:
        while running or (waiting and failures < max_failures):
            while waiting and len(running) < workers and failures < max_failures:
                item = waiting.pop(0)
                running[pool.submit(work, item)] = item
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                item, error = running.pop(future), future.exception()
                failures = failures + 1 if error else 0
                yield item, None if error else future.result(), error
