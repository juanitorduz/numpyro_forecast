# Factory files

These paths come from modeling-software-factory, which is derived from
ZazenCodes' `software-factory-claude-code-v2`. They are licensed under GPLv3.
The license text is in `factory/LICENSE`.

- `factory/`
- `.claude/skills/factory/`
- the nine factory agent files under each of `.claude/agents/` and
  `.omp/agents/`: `intake.md`, `spec-writer.md`, `builder.md`,
  `reviewer-code.md`, `reviewer-modeling.md`, `reviewer-security.md`,
  `groomer.md`, `groom-reviewer.md`, `groom-consolidator.md`

The rest of this repository keeps its own license.

To run the factory:

1. Label an open issue with the queue label and assign it to yourself.
2. Claude Code: `/factory run`. Oh My Pi, started at the repo root: `/skill:factory run`.
3. Read the draft pull request. You mark it ready and you merge it.
