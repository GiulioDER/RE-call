# Imports only point down between ranked layers

Date: 2026-12-22

Every module of the maintained packages has a rank in `docs/architecture_layers.toml`, whose
`[layer_names]` table says what each rank holds. At run time a module may import its own rank or a
lower one, never a higher one. `tools/architecture_map.py --check` enforces this in CI:

- An upward import is refused, including one made inside a function or by naming an export of the
  lazy `recall` facade.
- A cycle of run-time imports is refused, inside one rank too and including imports inside a
  function. Moving an import into a function does not make it legal.
- A cycle that exists only through imports under `TYPE_CHECKING` is tolerated, because those imports
  never run. They are outside the layer check as well.
- The 74 upward imports that the December 2026 review found and PR 1909 removed stay forbidden by
  name, whatever rank their modules hold later.
- Changing the rank of an existing module to make an import legal needs its reason in the pull
  request.

PR 1909 introduced the ranks and removed the 74 imports. PR 1923 made the check follow the facade's
lazy exports. PR 1925 removed the run-time cycles and refused new ones. PR 1926 ranked the facade and
eight Lite modules, and PR 1927 ranked the rest of Lite and ended the exemption for unranked modules.

## Considered Options

- **Allow a function-local import to break a cycle.** Rejected: the two modules still depend on each
  other, and the failure moves from import time to the first call.
- **Refuse type-only cycles too.** Rejected: they cannot fail at run time, and refusing them would
  move types away from the code that owns them only to satisfy the check.
- **Renumber to whole ranks.** Not done here. The fractions 1.5, 3.5, 3.75, 6.25 and 6.5 are in
  the first version of the policy, from PR 1909, which does not say why. Imports inside one rank are legal, so no import strictly needs
  a fraction: each could join a neighbouring rank and the check would still pass. What 3.5, 3.75,
  6.25 and 6.5 add is a refusal of the reverse import across the split. On 2026-12-22 the two modules
  at 1.5 import only rank 0 and are imported from rank 3 up, so that rank separates them from nothing
  they touch.

## Consequences

- A new module fails CI until its author gives it a rank. A rank is named exactly while it holds a
  module.
- Shared code has to move down, or be passed in by the caller, when a lower module needs it. That
  leaves more small modules.
- **A rank edit can silence the check.** Raising the importer or lowering the imported module makes
  most upward imports pass, and nothing in CI tells a correction from an evasion. Only review does,
  which is why the reason belongs in the pull request. The 74 named imports are the exception: a rank
  edit does not release them, though deleting their line does.
- The names and descriptions are prose. CI checks that they exist, not that a module fits the
  description of its rank.
- The check reads static imports. Plugin loading and imports built from strings are not seen.
