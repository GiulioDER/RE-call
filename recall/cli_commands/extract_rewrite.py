"""Compatibility registry for the `recall extract` and `recall rewrite` commands."""

from __future__ import annotations

import argparse

from recall.cli_commands import extract_cmd, rewrite_cmd


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    extract_cmd.register(sub)
    rewrite_cmd._declared_state = _declared_state
    rewrite_cmd._rejected_claims = _rejected_claims
    rewrite_cmd.register(sub)


_register_extract = extract_cmd._register_extract
_register_rewrite = rewrite_cmd._register_rewrite
_parse_status_vocabulary = extract_cmd._parse_status_vocabulary
_run_extract = extract_cmd._run_extract
_extraction_engine = extract_cmd._extraction_engine
_extract_root = extract_cmd._extract_root
_glob_corpus = extract_cmd._glob_corpus
_extract_paths = extract_cmd._extract_paths
_corpus_key = extract_cmd._corpus_key
_read_documents = extract_cmd._read_documents
_open_extraction_cache = extract_cmd._open_extraction_cache
_extract_and_print = extract_cmd._extract_and_print
_print_recheck = extract_cmd._print_recheck
_close_extraction_cache = extract_cmd._close_extraction_cache

_rejected_claims = rewrite_cmd._rejected_claims
_declared_state = rewrite_cmd._declared_state
_cmd_rewrite = rewrite_cmd._cmd_rewrite
_run_rewrite = rewrite_cmd._run_rewrite
_rewrite_verify = rewrite_cmd._rewrite_verify
_rewrite_plan = rewrite_cmd._rewrite_plan
_print_plan_entry = rewrite_cmd._print_plan_entry
_chosen_proposal = rewrite_cmd._chosen_proposal
_rewrite_reject = rewrite_cmd._rewrite_reject
_rewrite_apply = rewrite_cmd._rewrite_apply
