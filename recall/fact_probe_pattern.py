"""The child process a probe's pattern is matched in, apart from the server (`recall.fact_probes`).

It uses only the standard library, so the frozen program (`packaging/entry_install.py`) starts the
child without loading the server's modules.
"""

#: What a probe's pattern runs in, as `python -I -c`: the JSON list [time limit, pattern, text] on
#: stdin; on stdout `-` for no match, else the span of group 1, `-1 -1` when it took no part. On
#: POSIX nothing kills it when the server dies, so it stops itself a second of CPU past the limit.
PATTERN_CHILD = (
    "import json, re, sys\n"
    "limit, pattern, text = json.loads(sys.stdin.buffer.read())\n"
    "if sys.platform != 'win32':\n"
    "    import resource\n"
    "    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]\n"
    "    soft = int(limit) + 1 if hard == resource.RLIM_INFINITY else min(int(limit) + 1, hard)\n"
    "    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))\n"
    "found = re.search(pattern, text)\n"
    "sys.stdout.write('-' if found is None else '%d %d' % found.span(1))\n"
)
#: The argument a frozen RE-call program runs `PATTERN_CHILD` under (`packaging/entry_install.py`):
#: its `sys.executable` is that program, which has no `-c`.
PATTERN_CHILD_FLAG = "--probe-pattern"
