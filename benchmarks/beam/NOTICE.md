# Third party text in `benchmarks/beam/`

This directory is a research harness. It is not part of any package RE-call ships. One of its
files carries evaluation prompts copied from another project, so that a score is produced with the
benchmark's own text rather than a paraphrase of it. Sources and licences were read on 2026-10-20
at the commits named below.

## `prompts.py`: mem0ai/memory-benchmarks, Apache-2.0

| | |
|---|---|
| Source | `benchmarks/beam/prompts.py` in https://github.com/mem0ai/memory-benchmarks |
| Commit | `4b61c5d31b9c668a12b4f5e78064248a02c82d2b` (2026-05-13) |
| Copyright | Copyright 2025 Mem0.ai |
| Licence | Apache License 2.0. A copy of the licence, byte for byte the file at that commit, is in [LICENSE-mem0-memory-benchmarks.txt](LICENSE-mem0-memory-benchmarks.txt). The repository has no NOTICE file at that commit. |
| Changes | A header docstring was added at the top of the file. The prompt bodies are unchanged. |

Vendoring details and the reason for copying verbatim are in [UPSTREAM.md](UPSTREAM.md).
