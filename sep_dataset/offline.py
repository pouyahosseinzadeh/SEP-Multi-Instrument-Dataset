"""Explicit cache-only rebuilding without changing cached source contents."""
from contextlib import contextmanager
from contextvars import ContextVar


_CACHE_ONLY = ContextVar("sep_dataset_cache_only", default=False)


class OfflineCacheMiss(RuntimeError):
    """A required source is absent or invalid in a cache-only rebuild."""


@contextmanager
def cached_sources_only(enabled=True):
    # A nested operation cannot turn off its caller's cache-only requirement.
    token = _CACHE_ONLY.set(_CACHE_ONLY.get() or bool(enabled))
    try:
        yield
    finally:
        _CACHE_ONLY.reset(token)


def require_network_access(url, cache_path):
    """Call only after the source reader has tried its existing cache."""
    if _CACHE_ONLY.get():
        raise OfflineCacheMiss(
            "Cache-only rebuild needs an existing valid source at {} ({}). "
            "No download was attempted. Point --cache-dir to the cache used "
            "by the completed science-build, or restore this cached source."
            .format(cache_path, url))
