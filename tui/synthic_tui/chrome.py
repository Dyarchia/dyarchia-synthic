"""The chrome of the screen as pure functions: each takes plain data and returns a Rich renderable.

The application gathers the data and calls these; none of them reads the board, the policy or a widget.
How each part looks (glyphs, roles, measures) comes from ``theme``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rich.text import Text

from .theme import GLYPHS, MEASURES, STATUS, elapsed, money, number, paint, state_mark, state_style

STATUS_DROPS = ("run", "title", "steps", "context", "model", "name", "cost", "jobs", "waiting")
"""The order in which the status line gives up its items when the window is narrow. The state is never given up.
``title`` is how the first message begins, shown for a session without a name; ``name`` is one a person gave."""


@dataclass
class Status:
    """What the status line says about the run. ``calls`` are the running tool calls of the agent in focus, as
    ``(name, age)``; ``context`` is the last prompt and the size it compacts at, when both are known; ``agents`` is
    whether the run has any agent yet, for the items that need one."""

    title: str
    named: bool
    model: str
    state: str
    elapsed: float
    calls: list[tuple[str, str]]
    agents: bool
    spent: float
    cap: float | None
    context: tuple[int, int] | None
    steps: int
    waiting: int
    jobs: int
    run_id: str | None


def badge(state: str, tokens: dict[str, str], label: str = "") -> Text:
    """A state as the design system writes it: glyph and word in the colour of the state, on its tile."""
    return Text(f"{state_mark(state)[0]} {label or state}", style=state_style(tokens, state))


def fitted(items: dict[str, Text], room: int, rule: Text) -> Text:
    """The status items that fit in ``room`` columns, joined by ``rule``: items are dropped in ``STATUS_DROPS`` order."""
    keep = dict(items)

    def width() -> int:
        return sum(item.cell_len for item in keep.values()) + rule.cell_len * (len(keep) - 1)

    for name in STATUS_DROPS:
        if width() <= room:
            break
        keep.pop(name, None)
    return rule.join(keep.values())


def tabs_width(labels: Iterable[str]) -> int:
    """Columns the tabs take in the status line: each label with its padding, and the gap after it."""
    return sum(len(label) + MEASURES["tab_padding"] + MEASURES["tab_gap"] for label in labels)


def status_line(tokens: dict[str, str], status: Status, width: int, tabs: Iterable[str]) -> Text:
    """The state of the run, written after the tabs: what no longer fits is left out, never cut in half."""
    muted, ink, running = paint(tokens, "quiet"), paint(tokens, "text"), paint(tokens, "running")
    warning = paint(tokens, "warning")
    items: dict[str, Text] = {}
    if status.title:
        items["name" if status.named else "title"] = Text(status.title, style=ink)
    items["model"] = Text(status.model, style=muted)
    if status.state == "working":
        items["state"] = Text.assemble(("working ", running), (elapsed(status.elapsed), muted))
        if status.calls:
            name, age = status.calls[0]
            more = f" +{len(status.calls) - 1}" if len(status.calls) > 1 else ""
            items["state"].append(f"  {name} {age}{more}", style=running)
    else:
        label = "waiting for you" if status.state == "replied" else status.state
        items["state"] = Text(label, style=paint(tokens, STATUS.get(status.state, "error")))
    if status.agents:
        cap = status.cap
        warn = cap and status.spent >= MEASURES["alarm"] * cap
        items["cost"] = Text(money(status.spent) + (f" of {money(cap)}" if cap else ""), style=warning if warn else muted)
        if status.context is not None:
            items["context"] = Text(f"context {number(status.context[0])}/{number(status.context[1])}", style=muted)
        items["steps"] = Text(f"{number(status.steps)} step{'' if status.steps == 1 else 's'}", style=muted)
        if status.waiting:
            items["waiting"] = Text(f"{GLYPHS['question']} {status.waiting} waiting", style=paint(tokens, "question"))
    if status.jobs:
        items["jobs"] = Text(f"{status.jobs} job{'s' if status.jobs > 1 else ''} running", style=paint(tokens, "job"))
    if status.run_id:
        items["run"] = Text(f"session {status.run_id}", style=muted)
    faint = paint(tokens, "faint")
    rule = Text(f" {GLYPHS['rule']} ", style=faint)
    lead = Text(f"{GLYPHS['rule']} ", style=faint)
    room = width - MEASURES["page_margin"] - tabs_width(tabs) - lead.cell_len
    line = Text.assemble(lead, fitted(items, room, rule))
    line.no_wrap = True
    line.overflow = "ellipsis"
    return line


def roster_row(tokens: dict[str, str], agents: int, counts: dict[str, int], ended: int) -> Text:
    """One row that counts the agents by state, each count in the colour of its state."""
    line = Text(f"{agents} agents", style=paint(tokens, "quiet"), no_wrap=True)
    for state, count in counts.items():
        if count:
            line.append("  ")
            line.append(badge(state, tokens, f"{count} {state}"))
    if ended:
        line.append(f"  {ended} ended", style=paint(tokens, "quiet"))
    return line


def question_bar(tokens: dict[str, str], questions: list[tuple[str, float, str, str]]) -> Text:
    """The open questions, as ``(agent, seconds waited, reference, text)``: the first few, each under its badge."""
    text = Text()
    several = len(questions) > 1
    for at, (who, waited, ref, asked) in enumerate(questions[: MEASURES["asks"]]):
        text.append("\n" if at else "")
        text.append(badge("waiting", tokens))
        tag = f"  {ref}" if several else ""
        text.append(f"  {who}  {elapsed(waited)}{tag}\n", style=paint(tokens, "quiet"))
        text.append(asked.strip(), style=paint(tokens, "text"))
    return text


def menu_row(tokens: dict[str, str], name: str, about: str, others: list[str]) -> Text:
    """A command in the menu: its name, what it does, and in faint ink the other words that mean it."""
    row = Text(f"/{name:<{MEASURES['command']}} {about}", no_wrap=True)
    if others:
        row.append(f"  {', '.join(others)}", style=paint(tokens, "faint"))
    return row


def identity(tokens: dict[str, str], version: str, where: str) -> Text:
    """What the screen says about itself, once: the name and version, and where it works."""
    return Text.assemble(("Synthic", paint(tokens, "text")), f" {version}\n", where)
