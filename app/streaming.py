"""Per-invocation event sink, propagated to async LangGraph tasks."""

from contextvars import ContextVar

sink = ContextVar("turn_event_sink", default=None)


def emit(kind, value):
    listener = sink.get()
    if listener is not None:
        listener({"type": kind, "value": value})
