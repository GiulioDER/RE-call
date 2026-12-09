"""Characterisation of every diagnostic `recall.reasoning_graph._graph_diagnostics` emits.

One fixture yields each of its five kinds: an ambiguous reference, an unresolved reference, two
authored cycles (one whose walk enters it at a member other than its canonical first), orphaned
nodes and a duplicate entity candidate. The identities, members, references and messages are the
values the projection produced before its phases were split, as literals.
"""

from __future__ import annotations

from recall.reasoning_graph import build_reasoning_graph
from recall.types import Chunk


def _chunk(cid: str, file: str, supersedes: str | list[str] | None = None) -> Chunk:
    metadata: dict[str, object] = {"file": file}
    if supersedes is not None:
        metadata["supersedes"] = supersedes
    return Chunk(cid, file, "text", metadata)


def test_each_graph_diagnostic_kind_keeps_its_identity_members_and_message() -> None:
    """Characterisation: the full diagnostic list of a graph holding every kind.

    Red proof: `red_proofs.toml#reasoning-graph-cycle-id-uses-canonical-reference`.
    """
    chunks = [
        _chunk("a", "one/x.md"),
        _chunk("b", "two/x.md"),
        _chunk("n", "new.md", "x.md"),
        _chunk("v", "v2.md", "deleted.md"),
        _chunk("p", "p.md", "q.md"),
        _chunk("q", "q.md", "p.md"),
        _chunk("o", "lonely.md"),
        _chunk("a0", "a.md"),
        _chunk("z", "z.md", ["a.md", "m.md"]),
        _chunk("m", "m.md", "z.md"),
    ]

    graph = build_reasoning_graph(chunks, tenant_id="t", generation_id="g")

    files = {node.id: node.file for node in graph.nodes}
    pairs = {edge.id: (edge.from_file, edge.to_file) for edge in graph.authored_edges}
    observed = [
        (
            diagnostic.id,
            diagnostic.kind,
            tuple(files[node_id] for node_id in diagnostic.node_ids),
            tuple(pairs[edge_id] for edge_id in diagnostic.edge_ids),
            diagnostic.reference,
            diagnostic.message,
        )
        for diagnostic in graph.diagnostics
    ]
    assert graph.graph_id == "rg_graph_df8ff1fbd671b9943f94bc91"
    assert observed == [
        (
            "rg_diag_255a24f20cc0dd5a66cf034b",
            "ambiguous_reference",
            ("two/x.md",),
            (),
            "two/x.md",
            "supersession reference to two/x.md is ambiguous",
        ),
        (
            "rg_diag_31e4d280a158be78d99bd0df",
            "cycle",
            (),
            (("z.md", "m.md"), ("m.md", "z.md")),
            "m.md",
            "authored supersession cycle includes z.md, m.md",
        ),
        (
            "rg_diag_62556506bcdac9884c73e605",
            "orphaned_node",
            ("new.md",),
            (),
            "new.md",
            "new.md has no authored graph edges",
        ),
        (
            "rg_diag_748c28092e917238fe51b0c7",
            "orphaned_node",
            ("lonely.md",),
            (),
            "lonely.md",
            "lonely.md has no authored graph edges",
        ),
        (
            "rg_diag_7cd6f2ce4ded68d53312447b",
            "duplicate_entity_candidate",
            ("one/x.md", "two/x.md"),
            (),
            "x",
            "x resolves to multiple source candidates",
        ),
        (
            "rg_diag_85367e7e2e0d85d8c3f0de4c",
            "orphaned_node",
            ("two/x.md",),
            (),
            "two/x.md",
            "two/x.md has no authored graph edges",
        ),
        (
            "rg_diag_abea9a2c22eb1280bdf78c39",
            "orphaned_node",
            ("one/x.md",),
            (),
            "one/x.md",
            "one/x.md has no authored graph edges",
        ),
        (
            "rg_diag_b87c353e9a790f77fa10b980",
            "cycle",
            (),
            (("p.md", "q.md"), ("q.md", "p.md")),
            "p.md",
            "authored supersession cycle includes p.md, q.md",
        ),
        (
            "rg_diag_d71b83f5e59a0955061d5019",
            "ambiguous_reference",
            ("one/x.md",),
            (),
            "one/x.md",
            "supersession reference to one/x.md is ambiguous",
        ),
        (
            "rg_diag_f08d20813fd168d0e24e9dae",
            "unresolved_reference",
            (),
            (("deleted.md", "v2.md"),),
            "deleted.md",
            "supersession target deleted.md is not a projected source node",
        ),
    ]
