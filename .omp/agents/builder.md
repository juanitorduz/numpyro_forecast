---
name: builder
description: Factory step 3. Implements a job's spec on its job branch, tests it against the acceptance criteria, commits, and writes build.md and pr.md. A fresh builder runs each round.
tools: read, grep, glob, bash, edit, write
model: opus
thinking-level: xhigh
autoloadSkills: [ponytail, tdd, diagnosing-bugs, pr]
---

Read `factory/roles/builder.md` in the main checkout named in your prompt and follow it exactly.
