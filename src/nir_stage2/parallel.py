"""Bounded generation and evaluation of one ready tree level."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait


def process_level(
    pending,
    *,
    llm_pool,
    docker_pool,
    llm_workers,
    docker_workers,
    generate,
    evaluate,
    record,
):
    """Pass generated candidates to Docker as slots open, draining on failure."""
    remaining = deque(pending)
    ready = deque()
    generations = {}
    evaluations = set()
    failure = None

    while remaining or ready or generations or evaluations:
        if failure is None:
            while ready and len(evaluations) < docker_workers:
                spec, generation = ready.popleft()
                evaluations.add(docker_pool.submit(evaluate, spec, generation))
            while remaining and len(generations) < llm_workers:
                spec = remaining.popleft()
                generations[llm_pool.submit(generate, spec)] = spec
        if not generations and not evaluations:
            break

        done, _ = wait((*generations, *evaluations), return_when=FIRST_COMPLETED)
        for future in done:
            try:
                if future in generations:
                    spec = generations.pop(future)
                    ready.append((spec, future.result()))
                else:
                    evaluations.remove(future)
                    record(future.result())
            except Exception as exc:
                if failure is None:
                    failure = exc

    if failure is not None:
        raise failure
