---
name: builder
description: Factory step 3. Implements a job's spec on its job branch, tests it against the acceptance criteria, commits, and writes build.md and pr.md. A fresh builder runs each round.
tools: Read, Grep, Glob, Bash, Edit, Write
model: opus
effort: xhigh
skills:
  - ponytail:ponytail
  - mattpocock-skills:tdd
  - mattpocock-skills:diagnosing-bugs
  - mattpocock-skills:pr
---

Read `factory/roles/builder.md` in the main checkout named in your prompt and follow it exactly.
