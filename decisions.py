#!/usr/bin/env python3
"""The decision log: what the router decided, and what it was told.

A routing decision is invisible by construction. It happens before the agent
starts, the only trace it leaves is a model id on a transcript nobody reads,
and by the time the work comes back wrong the reasoning is gone. That makes
the one question worth asking about a router -- was it right? -- the one
question it cannot currently answer about itself.

Every front end appends here, so an ordinary session turns into a measurement
instead of an anecdote. explain.py reads it back; verify.py already knows what
each subagent actually ran on, and this is the other half of that join.

JSONL, append-only, because the writers are concurrent: route.py fans out
across twelve threads and Claude Code can start several dispatches at once,
each its own hook process. Read-modify-write on a shared JSON array loses
records under exactly the fan-out this repo exists to route.

One append write() is atomic against other appenders here because XNU holds
the vnode lock across the whole call, so record size is not the constraint --
measured clean at 48 KB a line, 16 processes, which a pipe's PIPE_BUF would
have torn long before. That is a kernel and filesystem property rather than a
POSIX guarantee: a log kept on NFS or SMB would need real locking.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import policy  # noqa: E402

# Overridable so selftest.py can exercise the log without appending to the one
# you are about to read back. A hook runs in its own process, so the seam has
# to be an environment variable rather than an argument.
LOG_DIR = pathlib.Path(os.environ.get("JEV_DECISIONS_DIR")
                       or policy.CACHE_DIR / "decisions")


def _retention_from_env(default: int = 90 * 24 * 3600) -> int:
    """Seconds to keep a log live. Unset, non-numeric or non-positive: default.

    Seven days was the original window and it was too short to be useful. A
    cost study or a threshold fit needs a population: replay.py puts an exact
    one-sided binomial bound at 149 failure-free downgrades, and a seven-day
    window demanded 149+ dispatches every week, sustained, with no gap, or the
    sample reset. Records run ~2 KB, so a year of heavy use is single-digit MB
    -- the short window was not buying anything a measurement is not worth
    more than. Same environment seam as LOG_DIR, and for the same reason: a
    hook runs in its own process.
    """
    try:
        got = int(os.environ.get("JEV_DECISIONS_RETENTION") or 0)
    except ValueError:
        return default
    return got if got > 0 else default


RETENTION = _retention_from_env()

# Enough to read the dispatch back and see what was scored, not enough to
# replay it byte for byte. What arrives here is uncut -- policy.STATE_LIMIT
# trims what is sent to Jev, not what route.py hands the log -- and fifty
# unbounded prompts is a log nobody opens twice. The original length is
# recorded alongside, so a short task and a cut one stay distinguishable.
TASK_LIMIT = 4_000

# The session id arrives from outside and lands in a filename.
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")

_pruned = False


def _archive_dir() -> pathlib.Path:
    """Where the retention window moves a log to.

    Derived on every call, never held as a module constant: both selftests
    reassign LOG_DIR after import, so a constant would bind whichever
    directory happened to be current when this module was first imported.
    """
    return LOG_DIR / "archive"


def _read_dirs(archived: bool) -> list[pathlib.Path]:
    """Directories to read a session from, oldest records first.

    archive/ leads, because it holds the records written before the ones still
    live -- so concatenating in this order keeps a session chronological even
    in the window where it has a file in both places.
    """
    return [_archive_dir(), LOG_DIR] if archived else [LOG_DIR]


def path_for(session: str, directory: pathlib.Path | None = None) -> pathlib.Path:
    """The log file for a session; live unless `directory` says otherwise.

    Writers always want the default. A new record belongs in the live
    directory even when this session already has an archived log, which is why
    this takes a directory rather than an `archived` flag.
    """
    name = _UNSAFE.sub("-", str(session)).strip("-.")[:120] or "unknown"
    return (directory if directory is not None else LOG_DIR) / f"{name}.jsonl"


# Bumped whenever a record gains or changes a field a reader depends on.
#   1 (implicit, no key): the decision and the task.
#   2: + provider, dispatch, outcome, and the raw Jev answer under `jev`.
SCHEMA = 2


def why_of(e: BaseException) -> str:
    """One spelling of a failure, for the `why` all three front ends write.

    jev.py reports its own failures as SystemExit carrying a sentence, so the
    type name would only get in the way; anything else reaching a front end is
    a bug rather than a message, and `KeyError: 'breadth'` without the type
    reads as the bare string 'breadth'. Uniform because calibration parses
    this field across providers, and a per-front-end spelling would have to be
    un-picked later.
    """
    return str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"


def record(session: str, label: str, default: str, decision: dict,
           task: str = "", dispatch: str | None = None) -> None:
    """Append one decision, including the ones that changed nothing.

    Holds are the whole point of logging this. All three front ends return
    early when the decision matches the tier already in use, so the asymmetry
    doing its job has always looked identical to the router not running.

    `dispatch` is the host's id for the spawn (Claude Code and Codex both call
    it tool_use_id). The label is a description someone wrote and repeats; the
    id is what a later outcome -- was the work this dispatch produced good
    enough? -- can be joined back on without guessing.

    `outcome` starts empty. It is the half of the record a threshold has to be
    fitted on, and nothing at decision time can know it.

    Never raises. It is called from a path that fails open, and a log that can
    take down a dispatch is worse than no log.
    """
    if not session:
        return
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        entry = {"schema": SCHEMA, "at": time.time(), "label": label,
                 "dispatch": dispatch or None, "provider": policy.PROVIDER.NAME,
                 "default": default, "task": task[:TASK_LIMIT],
                 "task_len": len(task), "outcome": None, **decision}
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        p = path_for(session)
        # Claim the file before appending to it. _prune() in a sibling hook
        # process decides by mtime and open(..., "a") does not touch it, so
        # resuming a session whose log has gone stale leaves a window where
        # the log is unlinked between this open and this write -- the record
        # then lands on a detached inode and is gone without an error.
        p.touch(exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)
        if not p.exists():
            # Lost it anyway: the prune had already stat'd before the touch.
            # The retry races nothing, since _prune() runs once per process.
            with open(p, "a", encoding="utf-8") as f:
                f.write(line)
        _prune()
    except Exception:
        pass


def read(session: str, limit: int | None = None,
         archived: bool = False) -> list[dict]:
    """One session's decisions, oldest first.

    `archived` also reads the copy the retention window moved under archive/,
    ahead of anything still live. Off by default, so the ordinary read stays a
    single open on the path it has always used.
    """
    out = []
    for d in _read_dirs(archived):
        try:
            text = path_for(session, d).read_text(encoding="utf-8",
                                                  errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn line from a killed writer costs one record, not the log
    return out[-limit:] if limit else out


def sessions(archived: bool = False) -> list[dict]:
    """Every session with a log, most recently written first.

    The hook front end has no way to tell you its session id, so `explain.py`
    with no argument has to be able to find the newest one by itself.

    `archived` folds in the logs the retention window moved aside. A session
    with a file in both places is still one session: the counts add and the
    newer mtime wins. `archived` on an entry means it was found only under
    archive/, so a reader can say where a row came from.
    """
    merged: dict[str, dict] = {}
    for d in _read_dirs(archived):
        for p in d.glob("*.jsonl"):
            try:
                at = p.stat().st_mtime
                count = sum(1 for _ in p.open(encoding="utf-8",
                                              errors="replace"))
            except OSError:
                continue
            live = d == LOG_DIR
            got = merged.get(p.stem)
            if got is None:
                merged[p.stem] = {"session": p.stem, "at": at,
                                  "count": count, "archived": not live}
            else:
                got["count"] += count
                got["at"] = max(got["at"], at)
                got["archived"] = got["archived"] and not live
    return sorted(merged.values(), key=lambda s: s["at"], reverse=True)


def _prune() -> None:
    """Move logs past the retention window into archive/, once per process.

    Per write would mean a directory scan per shard of a fan-out, to move
    something that has been expired for days either way.

    Archived rather than deleted. These records are the only corpus in the repo
    that holds a task, the answer it was scored by and the decision that came
    out together, and the subagent transcripts they join against are permanent
    -- so the log was the perishable half of a join whose other half never
    expires. The `unlink` this replaces destroyed 138 such records, scorer calls
    already paid for, and nothing noticed: the only readers glob the live
    directory. archive/ sits outside that glob, so the live directory stays
    small, which was the point, and the measurement survives.

    No reader looks in archive/ yet. Moving a file back up one level is enough
    to make explain.py and replay.py see it again.
    """
    global _pruned
    if _pruned:
        return
    _pruned = True

    cutoff = time.time() - RETENTION
    archive = _archive_dir()
    for p in LOG_DIR.glob("*.jsonl"):
        try:
            if p.stat().st_mtime >= cutoff:
                continue
            archive.mkdir(parents=True, exist_ok=True)
            dest = archive / p.name
            if dest.exists():
                # A session that wrote again after being archived once, and
                # then expired again. `replace` would drop the older half on
                # the floor -- the exact loss this function was changed to
                # stop -- so the two are joined instead. JSONL concatenates,
                # and _read_dirs already puts the archived records first.
                with dest.open("ab") as out, p.open("rb") as src:
                    shutil.copyfileobj(src, out)
                p.unlink()
            else:
                p.replace(dest)
        except OSError:
            pass
