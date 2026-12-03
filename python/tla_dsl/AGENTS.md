# AGENTS.md — Python Frontend (python/tla_dsl)

## Terminology and References

These rules apply to, but are not limited to, documentation, code comments, Issue/PR titles and descriptions, and git commit messages.

- `DSL` and its derived forms are legacy terminology. Prefer `CATLASS Python` wherever the change is contained; keep the original wording only where renaming would span file names, directories, or other broad-scope changes.
- Feature work may draw on external peer products, frameworks, or existing implementations for design reference. Do not name or otherwise identify them in project artifacts, and do not present them as the design source or comparison baseline. Describe functionality and implementation using CATLASS terminology instead. Names required by runtime dependencies, licenses, or law are exempt.

## Test Guidelines

### Execution

- pytest: `pytest python/tla_dsl/tests/`
- lit: `ninja check-tla-lit` (in build directory)

### Layout

Rule: assertion contains `hivm.*` → lit; otherwise → pytest.

**pytest** (`tests/`):

```text
tests/
├── conftest.py / _bootstrap.py        # shared infra only
├── frontend/                          # frontend-layer tests
│   └── ops/                           # Tla.td op tests; subdirs mirror lit topics
│       ├── vector/{simd,simt}/
│       ├── scalar/
│       ├── tensor/
│       ├── load-store/
│       ├── sync/
│       └── print/
├── fixtures/                          # shared test data
└── test_*.py                          # flat cases; further topical grouping in follow-up PRs
```

**lit** (`lit/`, op-lowering topics directly under lit/, no extra grouping layer):

```text
lit/
├── sync/                              # sync ops; cross-core/ + mutex/ subtopics
├── copy/
├── mmad/
├── vector/{simd,simt}/
├── scalar/
├── tensor/
├── control-flow/
├── print/
├── extern/
├── arch/                              # block/ub capacity limits
└── kernel/                            # kernel-level structure & ABI, regression template
```

### Naming

- **pytest** = snake_case: `tests/<area>[/<sub>]/test_<feature>.py`
- **lit** = kebab-case: positive → `topic-case.mlir`; errors → `topic-diagnostics.test`
  (multi-case → `BEGIN/END` blocks)

## API Documentation Translation

For paired API reference documents under `docs/en/api/**` and `docs/zh/api/**`, English is the authoritative source and the translation direction is English → Chinese. Apply the repository translation skill's Git-diff and block-alignment process with `docs/en/api/**` as the source and the matching `docs/zh/api/**` file as the target.

This direction override applies only to paired API references; do not infer a direction for unpaired or generated documentation.
