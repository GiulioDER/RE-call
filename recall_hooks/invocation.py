"""Timing shared by a hook entry point and the work it dispatches."""

#: When this hook process began handling its event (`time.monotonic()`), set by `main` and by the
#: Codex adapter. The client's hook timeout counts from process start, so a budget measured from
#: some later call, as the relay's once was, can run past it. None outside a hook process.
HOOK_STARTED: float | None = None
