"""The dashboard's configuration page: the redacted settings each RE-call process runs with.

A mixin of `recall.dashboard.server.DashboardApp`, split out as a pure move.
"""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recall.dashboard.response import Response, _e


class ConfigPageMixin:
    if TYPE_CHECKING:  # what this mixin uses of the app it is mixed into
        root: Path
        project_root: Path
        config_host: str
        config_command: str

        def _shell(self, **page: Any) -> bytes: ...

        def _html(self, body: bytes, status: int = HTTPStatus.OK) -> Response: ...

    # ------------------------------------------------------------------ configuration

    @staticmethod
    def _config_report_html(label: str, report: Mapping[str, Any], *, show_all: bool) -> str:
        """One redacted report as a card. Values arrive redacted; everything is still escaped."""
        problem = report.get("problem")
        launcher = report.get("launched_through")
        if launcher:
            # Its settings are read where the command runs, often another host's environment file,
            # so a verdict on the registered env block would be a verdict on the wrong thing.
            status = (
                f"<p class='warn-text'>Not checked: this server is launched through {_e(launcher)}, so it reads its "
                "settings where that command runs. Shown here: only the env block and command as registered. "
                "For a server on another host, start the dashboard with <code>--config-host</code>.</p>"
            )
        elif problem:
            status = f"<p class='warn-text'>The server would refuse to start: {_e(problem)}</p>"
        else:
            status = "<p class='ok-text'>Valid: the server's settings validation passes.</p>"
        argv = report.get("argv")
        command = f"<p class='muted'>launch command</p><pre>{_e(' '.join(str(a) for a in argv))}</pre>" if argv else ""
        unknown = report.get("unknown_recall_variables") or []
        unknown_html = (
            "<p class='muted'>Set, but not in the MCP server's settings schema (a typo, or a variable "
            "another part of RE-call reads, such as the CLI or this dashboard): "
            + ", ".join(f"<code>{_e(name)}</code>" for name in unknown) + "</p>"
        ) if unknown else ""
        rows: list[str] = []
        section = ""
        for entry in report.get("entries", []):
            if not isinstance(entry, Mapping) or (entry.get("state") != "set" and not show_all):
                continue
            if entry.get("section") != section:
                section = str(entry.get("section", ""))
                rows.append(f"<tr><th colspan='3' class='sec'>{_e(section)}</th></tr>")
            if entry.get("state") == "set":
                value = f"<code>{_e(entry.get('value'))}</code>"
            else:
                default = entry.get("default")
                value = f"<span class='muted'>unset{' · default ' + _e(default) if default else ''}</span>"
            rows.append(
                f"<tr><td><code>{_e(entry.get('name'))}</code></td><td>{value}</td>"
                f"<td class='muted'>{_e(entry.get('description'))}</td></tr>"
            )
        table = f"<table class='plain'>{''.join(rows)}</table>" if rows else "<p class='muted'>Nothing is set here.</p>"
        return f"<div class='card'><h3>{_e(label)}</h3>{status}{unknown_html}{command}{table}</div>"

    def _config_page(self, show_all: bool) -> Response:
        from recall.dashboard import config

        def attempt(label: str, produce: Any) -> str:
            try:
                return self._config_report_html(label, produce(), show_all=show_all)
            except config.ConfigUnavailable as exc:
                return f"<div class='card'><h3>{_e(label)}</h3><p class='warn-text'>Not available: {_e(exc)}</p></div>"

        servers = config.registered_servers(self.project_root)
        cards = [attempt("This machine: the environment the recall CLI and dashboard run in", config.local_report)]
        cards += [
            attempt(f"MCP server {server.name} ({server.scope} scope)", lambda server=server: config.server_report(server))
            for server in servers
        ]
        if not servers:
            cards.append(f"<div class='card muted'>No RE-call MCP server is registered for {_e(self.project_root)}.</div>")
        if self.config_host:
            cards.append(attempt(
                f"Remote: {self.config_host}",
                lambda: config.remote_report(self.config_host, self.config_command or config.DEFAULT_REMOTE_COMMAND),
            ))
        toggle = "<a href='/config'>show only what is set</a>" if show_all else "<a href='/config?all=1'>show every setting, with defaults</a>"
        body = (
            f"<p>{toggle}</p>" + "".join(cards)
            + "<p class='muted'>Each report comes from <code>python -m recall_mcp.config_report</code>, run where the values "
            "live. It withholds a value whose key is flagged secret or named like a credential, and replaces "
            "credential shapes it recognises in the values it shows (URL userinfo, credential query parameters, "
            "keyword passwords, authorization values); a credential in any other shape is shown. "
            "Read-only: change settings where they are set.</p>"
        )
        return self._html(
            self._shell(
                title="RE-call · configuration", active="config", root=self.root, pending=0,
                eyebrow="system · configuration", heading="Configuration",
                lede="What RE-call runs with here, in each registered MCP server, and on the remote host, with credential values withheld.",
                body=body,
            )
        )
