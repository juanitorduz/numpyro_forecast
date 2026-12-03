---
name: intake
description: Factory step 1. Reads a GitHub issue and decides whether it is worth building and at what scope (ACCEPT, NEEDS-INFO or REJECT), rates its risk and surfaces, and writes intake.md.
tools: read, grep, glob, write
model: fable
thinking-level: high
---

Read `factory/roles/intake.md` in the main checkout named in your prompt and follow it exactly.
