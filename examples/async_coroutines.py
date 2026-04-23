"""Asynchronous examples using `asyncio`, `async` and `await`.

Demonstrates:
- Nested async progress bars
- Coroutine send protocol with tqdm
- as_completed wrapper
- Concurrency-limited gather
- Async iteration timing statistics
"""
import asyncio

from tqdm.asyncio import tqdm, trange


def count(start=0, step=1):
    """Generator that counts from `start` with optional `step`.
    Supports `.send()` to reset the counter."""
    i = start
    while True:
        new_start = yield i
        if new_start is None:
            i += step
        else:
            i = new_start


async def simulate_work(task_id, duration):
    """Simulate async work with a given duration, returning task metadata."""
    await asyncio.sleep(duration)
    return {"task_id": task_id, "duration": duration}


async def failing_task(task_id):
    """A task that raises an exception for demonstrating return_exceptions."""
    await asyncio.sleep(0.01)
    raise ValueError(f"Task {task_id} failed")


async def main():
    N = int(1e6)

    # 1. Nested async progress bars
    async for row in tqdm(trange(N, desc="inner"), desc="outer"):
        if row >= N:
            break

    # 2. Coroutine send protocol
    with tqdm(count(), desc="coroutine", total=N + 2) as pbar:
        async for row in pbar:
            if row == N:
                pbar.send(-10)
            elif row < 0:
                assert row == -9
                break

    # 3. as_completed: should be ~1sec rather than ~50s due to async scheduling
    for i in tqdm.as_completed([asyncio.sleep(0.01 * i)
                                for i in range(100, 0, -1)], desc="as_completed"):
        await i

    # 4. Concurrency-limited gather: limit=5 ensures at most 5 tasks run at once
    tasks = [simulate_work(i, 0.01) for i in range(20)]
    results = await tqdm.gather(*tasks, desc="limited_gather", limit=5)
    assert len(results) == 20
    for i, r in enumerate(results):
        assert r["task_id"] == i, f"Result order mismatch at index {i}"

    # 5. Gather with return_exceptions
    mixed_tasks = [
        simulate_work(0, 0.01),
        failing_task(1),
        simulate_work(2, 0.01),
    ]
    results = await tqdm.gather(*mixed_tasks, desc="error_handling",
                                return_exceptions=True)
    assert isinstance(results[1], ValueError)

    # 6. Async iteration timing statistics
    async for _ in tqdm(range(1000), desc="timed", total=1000):
        pass


if __name__ == "__main__":
    asyncio.run(main())
