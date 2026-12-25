"""Where every field of an evaluation lives, decided before any GPU work starts (host side, no device).

A field holds its texture from the step that makes it to the last step that reads it. In document order most of the memory goes to
values defined early and read a hundred steps later. When that does not fit the texture budget, ``schedule`` runs the steps in a
better order (a value just before it is needed), and if that is not enough either, the fields that wait longest go to main memory
and come back when they are read; finished outputs go first, they are read back anyway. No value depends on any of this. What can
never fit is a single step, whose inputs, outputs and temporaries must be there at once: ``TooLarge``, before anything has run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

NEVER = 1 << 60


@dataclass(frozen=True)
class Step:
    """One node: what it reads, what it makes (name -> bytes) and the bytes it needs only while it runs. ``upload``: the outputs
    are arrays that wait in main memory already."""

    id: str
    reads: tuple
    makes: dict
    temps: int = 0
    upload: bool = False


@dataclass
class Schedule:
    order: list                                   # step ids
    evict: dict = field(default_factory=dict)     # step id -> fields that leave the GPU before it
    load: dict = field(default_factory=dict)      # step id -> fields that come (back) from main memory before it
    peak: int = 0                                 # most bytes on the GPU at once
    host: int = 0                                 # most bytes of fields in main memory at once
    moved: int = 0                                # bytes copied either way
    largest: int = 0                              # bytes of the largest single step
    tight: bool = False                           # planned for a budget: uploads come in when they are first read
    budget: int = 0


class TooLarge(Exception):
    def __init__(self, step: str, need: int):
        super().__init__(f"step {step} needs {need} bytes at once")
        self.step, self.need = step, need


def step_bytes(steps: list[Step]) -> dict:
    size = {k: b for s in steps for k, b in s.makes.items()}
    return {s.id: sum(size[k] for k in s.reads) + sum(s.makes.values()) + s.temps for s in steps}


def simulate(steps: list[Step], keep, budget: int | None = None) -> Schedule:
    """The steps in this order. ``keep``: the requested outputs, on the GPU until the end. With a ``budget`` the field whose next
    use is farthest away leaves whenever the next step does not fit."""
    keep, size, uses = set(keep), {}, {}
    for i, s in enumerate(steps):
        size.update(s.makes)
        for k in s.reads:
            uses.setdefault(k, []).append(i)
    r = Schedule([s.id for s in steps], tight=budget is not None)
    uploads = {k for s in steps if s.upload for k in s.makes}
    at = dict.fromkeys(size, 0)                   # how many of a field's uses are over
    here, host, now, held = {}, set(), 0, 0       # here: insertion ordered, so ties are decided the same way every time

    def next_use(k):
        u = uses.get(k, ())
        return u[at[k]] if at[k] < len(u) else NEVER

    for i, s in enumerate(steps):
        if s.upload and budget is not None:       # comes in when it is first read
            host.update(s.makes)
            continue
        load = [k for k in s.reads if k not in here]
        need = sum(size[k] for k in load) + sum(s.makes.values()) + s.temps
        r.largest = max(r.largest, need + sum(size[k] for k in s.reads if k in here))
        if budget is not None and now + need > budget:
            out = []
            for k in sorted((k for k in here if k not in s.reads), key=lambda k: (-next_use(k), k not in host, -size[k])):
                if now + need <= budget:
                    break
                out.append(k)
                now -= here.pop(k)
                if k not in host:
                    host.add(k)
                    held += size[k]
                    r.moved += size[k]
            if now + need > budget:
                raise TooLarge(s.id, now + need)
            r.evict[s.id] = out
        if load:
            r.load[s.id] = load
            r.moved += sum(size[k] for k in load)
        for k in (*load, *s.makes):
            here[k] = size[k]
            now += size[k]
        r.peak, r.host = max(r.peak, now + s.temps), max(r.host, held)
        for k in s.reads:
            at[k] += 1
        for k in (*s.reads, *s.makes):
            if next_use(k) == NEVER and k not in keep:
                if k in here:
                    now -= here.pop(k)
                if k in host:
                    host.discard(k)
                    held -= 0 if k in uploads else size[k]
    r.host = max(r.host, held + sum(size[k] for k in keep if k in here))
    return r


def _depth_first(steps: list[Step], ends: list[Step], key) -> list[Step]:
    """Every step right after what it reads, inputs in the order of ``key``."""
    makes = {k: s for s in steps for k in s.makes}
    seen, out = set(), []
    for end in ends:
        stack = [(end, None)]
        while stack:
            s, rest = stack.pop()
            if rest is None:
                if s.id in seen:
                    continue
                seen.add(s.id)
                rest = iter(sorted({makes[k].id: makes[k] for k in s.reads}.values(), key=key))
            for c in rest:
                if c.id not in seen:
                    stack += [(s, rest), (c, None)]
                    break
            else:
                out.append(s)
    return out


def orders(steps: list[Step]):
    """The document's order, then two that make a value just before it is needed: the input that needs the most memory first
    (Sethi and Ullman), and the last outputs first."""
    yield steps
    pos = {s.id: i for i, s in enumerate(steps)}
    maker = {k: s.id for s in steps for k in s.makes}
    own = {s.id: sum(s.makes.values()) for s in steps}
    need = {}
    for s in steps:
        now = most = 0
        for c in sorted({maker[k] for k in s.reads}, key=lambda c: own[c] - need[c]):
            most = max(most, now + need[c])
            now += own[c]
        need[s.id] = max(most, now + own[s.id] + s.temps)
    read = {maker[k] for s in steps for k in s.reads}
    ends = [s for s in steps if s.id not in read]
    yield _depth_first(steps, ends, lambda c: (own[c.id] - need[c.id], pos[c.id]))
    yield _depth_first(steps, ends[::-1], lambda c: pos[c.id])


def schedule(steps: list[Step], keep, budget: int) -> Schedule:
    """The plan for ``budget`` bytes of textures. As the document has it when that fits, with uploads first; else the order that
    copies the least to main memory and back. Raises TooLarge."""
    r = simulate(steps, keep)
    if r.peak <= budget:
        return r
    need = step_bytes(steps)
    worst = max(steps, key=lambda s: need[s.id])
    if need[worst.id] > budget:
        raise TooLarge(worst.id, need[worst.id])
    return min((simulate(o, keep, budget) for o in orders(steps)), key=lambda r: r.moved)


def free_ram() -> int | None:
    """Bytes of main memory programs can still take, or None when the system does not say."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) << 10
    except (OSError, ValueError):
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
