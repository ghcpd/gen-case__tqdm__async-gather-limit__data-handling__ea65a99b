"""
Asynchronous progressbar decorator for iterators.
Includes a default `range` iterator printing to `stderr`.

Usage:
>>> from tqdm.asyncio import trange, tqdm
>>> async for i in trange(10):
...     ...
"""
import asyncio
from sys import version_info
from time import monotonic

from .std import tqdm as std_tqdm

__author__ = {"github.com/": ["casperdcl"]}
__all__ = ['tqdm_asyncio', 'tarange', 'tqdm', 'trange']


class tqdm_asyncio(std_tqdm):
    """
    Asynchronous-friendly version of tqdm.
    """
    def __init__(self, iterable=None, *args, **kwargs):
        self._async_durations = []
        super().__init__(iterable, *args, **kwargs)
        self.iterable_awaitable = False
        if iterable is not None:
            if hasattr(iterable, "__anext__"):
                self.iterable_next = iterable.__anext__
                self.iterable_awaitable = True
            elif hasattr(iterable, "__next__"):
                self.iterable_next = iterable.__next__
            else:
                self.iterable_iterator = iter(iterable)
                self.iterable_next = self.iterable_iterator.__next__

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            t_start = monotonic()
            if self.iterable_awaitable:
                res = await self.iterable_next()
            else:
                res = self.iterable_next()
            duration = monotonic() - t_start
            self._async_durations.append(duration)
            self.update()
            return res
        except StopIteration:
            self.close()
            raise StopAsyncIteration
        except BaseException:
            self.close()
            raise

    @property
    def async_durations(self):
        """List of per-iteration durations (seconds) for async iterations."""
        return list(self._async_durations)

    @property
    def avg_async_duration(self):
        """Average per-iteration duration (seconds), or None if no data."""
        if not self._async_durations:
            return None
        return sum(self._async_durations) / len(self._async_durations)

    def _format_dict_extra(self):
        """Add async timing statistics to format_dict."""
        extra = {}
        if self._async_durations:
            extra['avg_async_duration'] = self.avg_async_duration
            extra['total_async_duration'] = sum(self._async_durations)
        return extra

    def send(self, *args, **kwargs):
        return self.iterable.send(*args, **kwargs)

    @classmethod
    def as_completed(cls, fs, *, loop=None, timeout=None, total=None, **tqdm_kwargs):
        """
        Wrapper for `asyncio.as_completed`.
        """
        if total is None:
            try:
                total = len(fs)
            except TypeError:
                fs = list(fs)
                total = len(fs)
        kwargs = {}
        if version_info[:2] < (3, 10):
            kwargs['loop'] = loop
        yield from cls(asyncio.as_completed(fs, timeout=timeout, **kwargs),
                       total=total, **tqdm_kwargs)

    @classmethod
    async def gather(cls, *fs, loop=None, timeout=None, total=None,
                     limit=None, return_exceptions=False, **tqdm_kwargs):
        """
        Wrapper for `asyncio.gather` with optional concurrency limiting.

        Parameters
        ----------
        limit  : int, optional
            Maximum number of concurrently running awaitables.
            If None (default), all awaitables run concurrently.
        return_exceptions  : bool, optional
            If True, exceptions in awaitables are treated as
            successful results and gathered in the result list.
        """
        sem = asyncio.Semaphore(limit) if limit is not None else None

        async def wrap_awaitable(idx, f):
            try:
                if sem is not None:
                    async with sem:
                        return idx, await f
                return idx, await f
            except BaseException as e:
                if return_exceptions:
                    return idx, e
                raise

        ifs = [wrap_awaitable(i, f) for i, f in enumerate(fs)]
        res = [await f for f in cls.as_completed(ifs, loop=loop, timeout=timeout,
                                                 total=total, **tqdm_kwargs)]
        # Sort by original submission index to preserve input order
        ordered = sorted(res)
        return [val for val, _idx in ordered]


def tarange(*args, **kwargs):
    """
    A shortcut for `tqdm.asyncio.tqdm(range(*args), **kwargs)`.
    """
    return tqdm_asyncio(range(*args), **kwargs)


# Aliases
tqdm = tqdm_asyncio
trange = tarange
