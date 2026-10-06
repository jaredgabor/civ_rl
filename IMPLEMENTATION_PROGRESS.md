# Civ-RL implementation progress

Current milestone: B — mutable state and legal actions (complete).

| Ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| T01 | Complete | Focused/full pytest: 1 passed; Ruff lint/format passed; locked offline sync made no changes. | Existing uv environment retained; pytest root import configured. |
| T02 | Complete | Focused pytest: 14 passed; full pytest: 15 passed; Ruff lint/format passed. | Fixed immutable unit/rules definitions and domain IDs. |
| T03 | Complete | Focused pytest: 12 passed after review fix; full pytest: 34 passed; Ruff lint/format passed. | Static odd-row map, validated terrain/features, canonical rivers, distance, and legacy ID decoder. |
| T04 | Complete | Focused visibility pytest: 7 passed; full pytest: 34 passed; Ruff lint/format and diff check passed. | Range-2 shot needs at least one clear shared intermediate tile; prototype renderer color lookup adjusted to separate terrain/features. |
| T05 | Complete | Focused pytest: 8 passed; full pytest: 42 passed; Ruff lint/format and diff check passed. | Stable array-backed IDs, immutable views, bounded HP, per-turn reset, persistent zero-HP city; removed prototype garrison/strength logic. |
| T06 | Complete | Focused pytest: 19 passed; full pytest: 61 passed; Ruff lint/format and diff check passed. | State owns copies of map/entities, preserves seeded RNG across copies, derives occupancy, validates bounds/uniqueness/HP/terminal consistency, and exports immutable snapshots. |
| T07 | Complete | Focused pytest: 8 passed; full pytest: 69 passed; Ruff lint/format and diff check passed. | Typed immutable actions/events, pure legal discovery, city-only attacks, fixed-order action list, and shared river movement quote; full-movement river exception requires no prior move. |

Current blockers: None.

Next ticket: T08 (Milestone C). Do not start until the user asks to continue.
