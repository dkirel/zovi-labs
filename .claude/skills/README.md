# Skills

Claude Code loads the skills in this folder in every session on this repo.

| Skill | Source | Version |
|---|---|---|
| `langfuse/` | [langfuse/skills](https://github.com/langfuse/skills), folder `skills/langfuse` (MIT) | 1.15.0, commit `e2b82c9d6b83520c1cba5476c98b3f9973f0d42d` |

`langfuse/` is an exact copy, plus the source's `LICENSE`. Do not edit it: where this repo does something
differently, say so under "Langfuse skill" in the root `CLAUDE.md`.

To update it, replace the folder with the one from a newer commit, copy `LICENSE` again, and change the
version above. Read the diff before merging, `allowed-tools` in `SKILL.md` above all: those commands run
without asking while the skill is active. Two of them allow more than they seem to:

- `Bash(curl *langfuse.com/*)` matches any `curl` command that has `langfuse.com/` somewhere in it, so also
  uploads to other hosts and writes to our Langfuse project. The `ask` rule in `.claude/settings.json` wins
  over it. Keep that rule, and change it if the skill's rule changes.
- The `npx @langfuse/cli` rules name no version, so they can run any new release. The command in `CLAUDE.md`
  has a fixed version, which those rules do not match, so it asks first. Update the version there on purpose.
