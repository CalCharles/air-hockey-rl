# Agent instructions

Project context — code paths, configs, tasks, sysid parameters, conventions — is in [`CLAUDE.md`](CLAUDE.md). Read it before making changes. This file holds the logbook rules, which apply to every agent (Claude Code, Codex, Cursor, …).

## Logbooks

Two logbooks record the work in this repository:

- [`docs/experiment_logbook.md`](docs/experiment_logbook.md): every experiment run or analyzed (training campaigns, evaluations, sysid fits, data analyses).
- [`docs/agent_logbook.md`](docs/agent_logbook.md): every substantive agent task, including documentation-only work.

### Maintenance rules

- **"Update log books" and its spelling variants** mean: reconcile both logbooks against the work done since their latest entries. Check the recent conversation, changes, commits and saved artifacts, and add only new substantive work. Use saved evidence. Maintaining the logbooks does not authorize running more experiments.
- **Where entries go.** Substantive agent tasks go in the agent logbook. Experiments run or analyzed go in the experiment logbook. Documentation-only tasks need no experiment entry.
- **Order and IDs.** Keep entries and their tables of contents newest first. IDs are permanent and sequential, numbered independently for experiments (`E001`, …) and tasks (`A001`, …). Give every entry an explicit stable anchor (`<a id="e067"></a>`) and add it to the table of contents.
- **Headings** read `## <ID> — YYYY-MM-DD HH:MM:SS ±HH:MM — <title>`. Use actual times, in America/Chicago (the user's timezone) with the numeric offset. Never invent exact run times; label recording milestones, such as commit times or write-up times, as such.
- **Every entry starts with one sentence** stating the task or the finding, then the details:
  - Experiments use the template in the logbook: question, timing and status, setup, results, plot, interpretation and limits, artifacts and reproduction, related task.
  - Tasks use: scope, work and decisions, deliverables, validation, unresolved work, related experiment.
- **Status.** Distinguish completed, running, failed, interrupted and planned work. Report evidence, configurations, commands, Slurm job IDs, limitations and outcomes truthfully. Include failures and negative results.
- **Preserve history.** Add dated corrections or status updates instead of silently rewriting earlier findings. Avoid duplicate entries, and cross-link related experiment and task entries.
- **Plots.** Embed at least one representative plot directly in each experiment entry when one is available. Use a relative image link, meaningful alt text and a sentence saying what the plot shows. Run directories (`runs/`, …) are gitignored, so copy the representative figure into `docs/assets/experiments/<ID>/` before linking it. If no plot exists, say so.
- **Detailed write-ups.** When a study needs more room, put the detailed methods, analysis, extra plots and result tables in `docs/experiments/YYYY-MM-DD_HH-MM_<slug>.md` and link it from the entry. Keep the representative plot and the key finding in the logbook itself.
- **Frozen history.** `notes/scratch/experiments/` (dated write-ups up to 2026-11-23, plus `INDEX.md`) and the older long-form logs in `notes/scratch/` are frozen. Do not add to them. Corrections go in new logbook entries.
- **Canonical docs.** Stable conclusions can still be reflected in the canonical docs (`notes/docs/…`, `CLAUDE.md`), with a link to the logbook entry as the source of truth instead of restating its data.
- **Before finishing**, check the links, images, anchors and tables of contents. Run implementation tests when code changed, not for prose-only edits.
