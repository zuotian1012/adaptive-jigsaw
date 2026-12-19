"""Bounded parallel download prefetch with strictly ordered consumption."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time

def ordered_prefetch(items, download, *, workers: int, capacity: int, on_submit=None):
    if workers < 1 or capacity < 1:
        raise ValueError("workers and capacity must be positive")
    pool = ThreadPoolExecutor(max_workers=workers)
    source = iter(items)
    queue = deque()
    def submit_next():
        try:
            item = next(source)
        except StopIteration:
            return False
        if on_submit is not None:
            on_submit(item)
        queue.append((item, pool.submit(download, item)))
        return True
    try:
        for _ in range(capacity):
            if not submit_next():
                break
        while queue:
            item, future = queue.popleft()
            start = time.perf_counter()
            result = future.result()
            wait_seconds = time.perf_counter() - start
            yield item, result, wait_seconds
            submit_next()
    finally:
        for item, future in queue:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
