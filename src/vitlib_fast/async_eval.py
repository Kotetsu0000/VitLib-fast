"""Bounded asynchronous evaluation for overlapping CPU work with training."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Callable


class AsyncEvaluator:
    """Stage CUDA tensors to pinned host memory and evaluate on worker threads.

    The default single worker avoids OpenMP oversubscription. ``max_pending``
    bounds pinned-memory use when a training loop produces images faster than
    evaluation consumes them.
    """

    def __init__(self, max_workers: int = 1, max_pending: int = 2):
        if max_workers < 1 or max_pending < max_workers:
            raise ValueError("max_workers must be positive and max_pending >= max_workers")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vitlib-fast-eval")
        self._slots = BoundedSemaphore(max_pending)
        self._streams: dict[object, object] = {}

    def _stage(self, value):
        if value.__class__.__module__.split(".", 1)[0] != "torch" or not value.is_cuda:
            return value, None, None
        import torch

        device = value.device
        stream = self._streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._streams[device] = stream
        source = value.detach()
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.current_stream(device))
            converted = source.to(dtype=torch.uint8)
            host = torch.empty(converted.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
            host.copy_(converted, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return host, event, converted

    def submit(self, function: Callable, pred_img, ans_img, /, **kwargs) -> Future:
        """Submit any VitLib-fast evaluation callable and return a Future."""
        self._slots.acquire()
        try:
            pred_host, pred_event, pred_keepalive = self._stage(pred_img)
            ans_host, ans_event, ans_keepalive = self._stage(ans_img)

            def run():
                # Keep converted GPU tensors alive until DMA has completed.
                _ = pred_keepalive, ans_keepalive
                if pred_event is not None:
                    pred_event.synchronize()
                if ans_event is not None:
                    ans_event.synchronize()
                pred_value = pred_host.numpy() if hasattr(pred_host, "numpy") else pred_host
                ans_value = ans_host.numpy() if hasattr(ans_host, "numpy") else ans_host
                return function(pred_value, ans_value, **kwargs)

            future = self._executor.submit(run)
            future.add_done_callback(lambda _: self._slots.release())
            return future
        except BaseException:
            self._slots.release()
            raise

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.shutdown(wait=True)
        return False
