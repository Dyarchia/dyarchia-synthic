"""The four views of a run. Each one draws the same ``Board`` and none of them talks to the engine.

``Column`` is one conversation. ``Panes`` puts the agents on the left, the conversation of one of them in
the centre and the full text of a step on the right. ``Fleet`` sets the agents side by side. ``Ledger`` is
the run as a table, one row per step. Only the view on screen is kept up to date: switching rebuilds it.
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.constrain import Constrain
from rich.cells import cell_len
from rich.markdown import BlockQuote, CodeBlock, Heading, ListElement, Markdown, Paragraph
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from textual.app import ComposeResult
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Rule, Static

from .board import LIVE, ROOT, AgentView, Board, Step, ticking
from .theme import elapsed, money, number, seconds, state_mark

VIEWS = {"column": "Column", "panes": "Panes", "fleet": "Fleet", "ledger": "Ledger"}
SHOWN = 400
"""Steps a list keeps on screen; older ones stay in the journal and in ``synthic show``."""
TAIL = 60
"""Characters of the last output line shown beside a running command."""
MEASURE = 100
"""Columns a line of prose may take. Code blocks, tables and tool lines are not prose: they use the room there is."""
CLIP = 8
"""Lines of a message a list of steps shows when the full text is on screen beside it."""
NAME = 8
"""Columns the name of an agent takes before its entry, at least."""
BARS = " ▁▂▃▄▅▆▇█"
CHART = 48
"""Columns the spend chart takes at most: wider, a short run draws a slab instead of a curve."""


class Empty(Static):
    """What a part of a view says while there is nothing to draw in it: one quiet line."""

    def __init__(self, text: str, classes: str = "") -> None:
        super().__init__(text, classes=f"empty {classes}".strip())


class StepPicked(Message):
    def __init__(self, step: Step) -> None:
        super().__init__()
        self.step = step


class AgentPicked(Message):
    def __init__(self, agent_id: str) -> None:
        super().__init__()
        self.agent_id = agent_id


class FlatHeading(Heading):
    """A heading as a line of ink: no box, no centring."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        self.text.justify = "left"
        yield self.text


def narrow(options: ConsoleOptions) -> ConsoleOptions:
    return options.update(max_width=min(options.max_width, MEASURE))


class FlatParagraph(Paragraph):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield Constrain(self.text, MEASURE)


class FlatList(ListElement):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield from super().__rich_console__(console, narrow(options))


class FlatQuote(BlockQuote):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield from super().__rich_console__(console, narrow(options))


class FlatCode(CodeBlock):
    """A code block as it was written, with no syntax colours: one sunken rectangle as wide as its longest line.
    Where the reader has little room and came for the shape of the text, its lines are cut instead of folded."""

    wrap = True

    @classmethod
    def create(cls, markdown: Markdown, token: Any) -> FlatCode:
        block = super().create(markdown, token)
        block.wrap = getattr(markdown, "wrap_code", True)
        return block

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = str(self.text).rstrip().expandtabs(4).splitlines() or [""]
        width = max(cell_len(line) for line in lines)
        block = chr(10).join(f" {line}{' ' * (width - cell_len(line))} " for line in lines)
        yield Text(block, style=console.get_style("markdown.code_block"), no_wrap=not self.wrap, overflow="ellipsis")


def literal(markup: str) -> str:
    """``markup`` with every backslash outside code doubled, so Markdown prints it: a model writes Windows
    paths in its prose, and the one before the dot of a ``.synthic`` folder must not be lost."""
    out, fenced = [], False
    for line in markup.split(chr(10)):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and "\\" in line:
            parts = line.split("`")
            line = "`".join(part.replace("\\", "\\\\") if at % 2 == 0 else part for at, part in enumerate(parts))
        out.append(line)
    return chr(10).join(out)


class Prose(Markdown):
    """What the model says, as Markdown drawn in ink alone: structure stays, colour and weight do not."""

    elements = {
        **Markdown.elements, "heading_open": FlatHeading, "fence": FlatCode, "code_block": FlatCode,
        "paragraph_open": FlatParagraph, "bullet_list_open": FlatList, "ordered_list_open": FlatList,
        "blockquote_open": FlatQuote,
    }

    def __init__(self, markup: str, tokens: dict[str, str], wrap_code: bool = True) -> None:
        super().__init__(literal(markup))
        self.wrap_code = wrap_code
        ink, muted, sunken = tokens["ink"], tokens["ink-muted"], tokens["ground-sunken"]
        plain = {f"markdown.{name}": ink for name in ("paragraph", "text", "strong", "em", "emph", "s", "item", "list")}
        heads = {f"markdown.h{level}": ink for level in range(1, 8)}
        self.theme = Theme({
            **plain, **heads, "markdown.h1.border": ink,
            "markdown.code": f"{ink} on {sunken}", "markdown.code_block": f"{ink} on {sunken}",
            "markdown.block_quote": muted, "markdown.item.bullet": muted, "markdown.item.number": muted,
            "markdown.hr": tokens["hairline"], "markdown.link": muted, "markdown.link_url": muted,
        })

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        with console.use_theme(self.theme):
            drawn = list(super().__rich_console__(console, options))
        yield from drawn


def cut(text: str, width: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: max(0, width - 1)] + "…"


def badge(state: str, tokens: dict[str, str], label: str = "") -> Text:
    """A state as the design system writes it: glyph and word in the colour of the state, on its tile."""
    glyph, colour = state_mark(state)
    tile = tokens.get(f"{colour}-tile")
    return Text(f"{glyph} {label or state}", style=f"{tokens[colour]} on {tile}" if tile else tokens[colour])


def name_of(board: Board, agent_id: str) -> str:
    """What an agent is called on screen: its role, or its id when two agents share the role."""
    view = board.agents.get(agent_id)
    if view is None or not view.role:
        return agent_id
    twins = [other for other in board.agents.values() if other.role == view.role]
    return view.role if len(twins) == 1 else f"{view.role} {agent_id}"


def brief(line: str) -> str:
    """A tool line with every path cut to its last part, for the places where a line has little room."""
    return " ".join("…/" + word.rsplit("/", 1)[1] if word.count("/") > 1 else word for word in line.split(" "))


def headline(text: str) -> str:
    """The first line of a message that says something. A message that opens with a code block says so,
    since the first line of a drawing or of a listing tells nothing."""
    lines = [line.strip() for line in text.strip().splitlines()]
    if lines and lines[0].startswith("```"):
        inside = next((at for at, line in enumerate(lines[1:]) if line.startswith("```")), len(lines) - 1)
        return f"code block, {inside} line{'' if inside == 1 else 's'}"
    first = next((line for line in lines if line), "")
    return first.lstrip("#> ").replace("**", "").replace("`", "")


def said(text: str, tokens: dict[str, str], clip: int = 0, wrap_code: bool = True) -> RenderableType:
    """What the model said, as Markdown; with ``clip``, its first lines and how many more there are."""
    lines = text.strip().splitlines()
    if not clip or len(lines) <= clip:
        return Prose(text, tokens, wrap_code)
    more = len(lines) - clip
    note = Text(f"… {more} more line{'' if more == 1 else 's'}", style=tokens["ink-faint"])
    return Group(Prose(chr(10).join(lines[:clip]), tokens, wrap_code), note)


def led(who: str, width: int, content: RenderableType, tokens: dict[str, str]) -> RenderableType:
    """An entry with the name of its agent in a column of its own, so every entry starts at the same place."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(width=width, no_wrap=True, style=tokens["ink-muted"])
    grid.add_column()
    grid.add_row(cut(who, width), content)
    return grid


def outcome(step: Step, tokens: dict[str, str], now: float) -> Text:
    """How a tool call stands: its age while it runs, that it went on as a job, or how it ended. A call that
    is not a command and went well says nothing: the line of the call is the whole news."""
    if step.result == "running":
        return Text(f"running {ticking(now - step.ts)}", style=tokens["tide"])
    if step.job:
        if step.result.endswith("running"):
            return Text(f"still running as job {step.job} after {seconds(step.seconds or 0.0)}", style=tokens["sun"])
        return Text(step.result, style=tokens["ink-muted"])
    if step.name != "sh" and step.result == "ok":
        return Text()
    took = f" in {seconds(step.seconds)}" if step.seconds is not None else ""
    return Text(f"{step.result}{took}", style=tokens["down" if step.error else "ink-muted"])


class ToolLine:
    """A tool call on one row. Where the row is short the call gives way, never how it stands; the last line
    of output of a running command comes last and only where there is room for it."""

    def __init__(self, step: Step, call: str, how: Text, tokens: dict[str, str]) -> None:
        self.step, self.call, self.how, self.tokens = step, call, how, tokens

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        tokens, step, width = self.tokens, self.step, options.max_width
        taken = 2 + (self.how.cell_len + 2 if self.how.plain else 0)
        line = Text("● ", style=tokens["tide"] if step.result == "running" else tokens["ink-muted"], no_wrap=True, overflow="ellipsis")
        line.append(cut(self.call, max(8, min(MEASURE, width - taken))), style=tokens["ink-muted"])
        if self.how.plain:
            line.append("  ")
            line.append(self.how)
        left = width - line.cell_len - 2
        if step.tail and step.result == "running" and left >= 8:
            line.append("  " + cut(step.tail, min(TAIL, left)), style=tokens["ink-faint"])
        yield line


def body(
    step: Step, tokens: dict[str, str], who: str = "", plain: bool = False, now: float = 0.0, clip: int = 0, width: int = NAME
) -> RenderableType:
    """One step as an entry of a conversation. ``who`` names its agent, in a column ``width`` wide; ``plain``
    is for a narrow list: paths of a tool line are shortened and code is cut, not folded; ``clip`` shortens what
    the model said."""
    ink, muted = tokens["ink"], tokens["ink-muted"]
    content: RenderableType
    match step.kind:
        case "user":
            content = Constrain(Text("> " + step.text, style=ink), MEASURE)
        case "text":
            content = said(step.text, tokens, clip, not plain)
        case "tool":
            content = ToolLine(step, brief(step.text) if plain else step.text, outcome(step, tokens, now), tokens)
        case "question":
            open_ = step.result == "waiting"
            content = Constrain(Text.assemble(("◆ ", tokens["clay"] if open_ else muted), (step.text, ink if open_ else muted)), MEASURE)
        case "end":
            glyph, colour = state_mark(step.result)
            mark = Text(f"{glyph} {step.result}", style=tokens[colour])
            content = Group(said(step.text, tokens, clip, not plain), mark) if step.text.strip() else mark
        case _:
            content = Constrain(Text.assemble(("! ", tokens["sun"]), (step.text, muted)), MEASURE)
    return led(who, width, content, tokens) if who else content


class Entry(Static):
    def __init__(self, step: Step, content: RenderableType, classes: str = "") -> None:
        super().__init__(content, classes=classes)
        self.step = step

    def on_click(self) -> None:
        self.post_message(StepPicked(self.step))


class Stream(VerticalScroll):
    """A conversation: one entry per step, the newest at the bottom."""

    can_focus = False

    def __init__(self, board: Board, agent_id: str | None = None, plain: bool = False, clip: int = 0, **more: Any) -> None:
        super().__init__(**more)
        self.board = board
        self.agent_id = agent_id
        self.plain = plain
        self.clip = clip
        self.items: dict[int, Entry] = {}
        self.marked: int | None = None
        self.last: bool | None = None
        self.named: tuple[str, ...] = ()

    def on_resize(self) -> None:
        """A shorter list (a smaller window, a notice or a menu that opened under it) keeps showing its end."""
        if self.app.follow:
            self.scroll_end(animate=False)

    def mine(self, step: Step) -> bool:
        return self.agent_id is None or step.agent == self.agent_id

    def _entry(self, step: Step) -> Entry:
        dense = step.kind in ("tool", "question", "note")
        gap = " gap" if self.last is not None and not (dense and self.last) else ""
        self.last = dense
        entry = Entry(step, self._body(step), classes=f"entry {step.kind}{gap}")
        self.items[step.n] = entry
        return entry

    def names(self) -> tuple[str, ...]:
        """The names written before the entries: those of every agent when the list mixes several, none otherwise."""
        if self.agent_id is not None or len(self.board.agents) < 2:
            return ()
        return tuple(name_of(self.board, agent_id) for agent_id in self.board.agents)

    def _body(self, step: Step) -> RenderableType:
        names = self.names()
        who = name_of(self.board, step.agent) if names else ""
        width = min(max([NAME, *map(len, names)]), 2 * NAME)
        return body(step, self.app.tokens, who, self.plain, self.board.now(), self.clip, width)

    def renamed(self) -> None:
        """An agent appeared or took another name: entries drawn under the old names are drawn again."""
        if self.names() != self.named:
            self.rebuild(self.agent_id)

    def rebuild(self, agent_id: str | None = None) -> None:
        self.agent_id = agent_id
        view = None if agent_id is None else self.board.agents.get(agent_id)
        steps = self.board.steps if agent_id is None else (view.steps if view else [])
        self.remove_children()
        self.items, self.last, self.named = {}, None, self.names()
        self.mount(*[self._entry(step) for step in steps[-SHOWN:]])
        self.scroll_end(animate=False)

    def add(self, step: Step) -> None:
        if not self.mine(step):
            return
        if len(self.items) >= SHOWN:
            oldest = min(self.items)
            self.items.pop(oldest).remove()
        self.mount(self._entry(step))
        if self.app.follow:
            self.scroll_end(animate=False)

    def change(self, step: Step) -> None:
        entry = self.items.get(step.n)
        if entry is not None:
            entry.update(self._body(step))
            if self.app.follow:
                self.scroll_end(animate=False)

    def mark(self, step: Step | None) -> None:
        if self.marked in self.items:
            self.items[self.marked].remove_class("selected")
        self.marked = step.n if step is not None else None
        if self.marked in self.items:
            entry = self.items[self.marked]
            entry.add_class("selected")
            entry.scroll_visible(animate=False)


class Head(Widget):
    """A header row: a label on the left, a note on the right, both in muted ink."""

    def __init__(self, label: str, note: str = "", **more: Any) -> None:
        super().__init__(**more)
        self.label, self.note = label, note

    def set(self, label: str, note: str = "") -> None:
        self.label, self.note = label, note
        self.refresh()

    def render(self) -> Text:
        width, muted = self.size.width, self.app.tokens["ink-muted"]
        note = cut(self.note, max(0, width - len(self.label) - 2))
        return Text(self.label + " " * max(1, width - len(self.label) - len(note)) + note, style=muted, no_wrap=True)


class Detail(Vertical):
    """The full text of the selected step: a tool output, a diff, or what the model said."""

    def __init__(self, board: Board, meters: bool = False, **more: Any) -> None:
        super().__init__(**more)
        self.board = board
        self.meters = meters
        self.pending: Any = None

    def compose(self) -> ComposeResult:
        yield Head("DETAIL", classes="head")
        yield Rule(classes="rule")
        with VerticalScroll(classes="detail-body") as scroll:
            scroll.can_focus = False
            yield Static("", classes="detail-text")
        if self.meters:
            yield Meters(self.board)

    def show(self, step: Step | None) -> None:
        tokens = self.app.tokens
        head = self.query_one(Head)
        if step is None:
            head.set("DETAIL")
            self.query_one(".detail-text", Static).update(Text("Nothing selected", style=tokens["ink-faint"]))
            return
        head.set("DETAIL", f"{name_of(self.board, step.agent)}  #{step.n}  {time.strftime('%H:%M:%S', time.localtime(step.ts))}")
        self.draw(step, fetch=False)
        self.query_one(".detail-body", VerticalScroll).scroll_home(animate=False)
        if self.pending is not None:
            self.pending.stop()
        self.pending = None if self.board.known(step) else self.set_timer(0.3, lambda: self.draw(step, fetch=True))

    def draw(self, step: Step, fetch: bool) -> None:
        """Write what is known at once; the output of a call that just ended is read a moment later."""
        if fetch and step is not self.app.selected:
            return
        tokens = self.app.tokens
        if step.kind in ("text", "end") and step.text.strip():
            self.query_one(".detail-text", Static).update(Prose(step.text, tokens, wrap_code=False))
            return
        if step.kind == "question":
            open_ = step.result == "waiting"
            mark = badge("waiting", tokens) if open_ else Text(step.result, style=tokens["ink-muted"])
            waited = Text(f"  {elapsed(self.board.now() - step.ts)}" if open_ else "", style=tokens["ink-muted"])
            reply = Text.assemble(("REPLY\n", tokens["ink-muted"]), ("/answer ", tokens["ink"]), ("and your reply", tokens["ink-muted"]))
            parts = [Text.assemble(mark, waited), Text(), Text(step.text, style=tokens["ink"]), *([Text(), reply] if open_ else [])]
            self.query_one(".detail-text", Static).update(Group(*parts))
            return
        tones = {"ink": tokens["ink"], "muted": tokens["ink-muted"], "up": tokens["up"], "down": tokens["down"]}
        text = Text()
        for tone, line in self.board.detail(step, fetch)[:2000]:
            text.append(line + "\n", style=tones[tone])
        self.query_one(".detail-text", Static).update(text)


class Meters(Widget):
    """Context of the agent in focus and budget of the run, as two small tracks."""

    def __init__(self, board: Board, **more: Any) -> None:
        super().__init__(**more)
        self.board = board

    def render(self) -> Text:
        app, width = self.app, self.size.width
        tokens = app.tokens
        text = Text(no_wrap=True)
        for label, used, limit, figure in app.gauges():
            share = min(1.0, used / limit) if limit else 0.0
            track = max(4, width - 9)
            on = round(share * track)
            percent = f"{share * 100:.1f}".replace(".", ",") + " %"
            text.append(label + " " * max(1, width - len(label) - len(figure)), style=tokens["ink-muted"])
            text.append(figure + "\n", style=tokens["ink"])
            text.append("▄" * on, style=tokens["sun"] if share >= 0.8 else tokens["ink-muted"])
            text.append("▁" * (track - on), style=tokens["line-control"])
            text.append(percent.rjust(width - track) + "\n\n", style=tokens["ink-muted"])
        return text


class AgentCard(Widget):
    """An agent in a list: name and spend, then state and model."""

    def __init__(self, board: Board, view: AgentView, **more: Any) -> None:
        super().__init__(**more)
        self.board, self.view = board, view

    def on_click(self) -> None:
        self.post_message(AgentPicked(self.view.id))

    def render(self) -> Text:
        tokens, width, view = self.app.tokens, self.size.width, self.view
        pad = "  " * min(view.depth, 3)
        name, cost = pad + cut(name_of(self.board, view.id), width - len(pad) - 9), money(view.cost)
        mark = badge(view.state, tokens)
        model = self.app.model_of(view.id)
        text = Text(no_wrap=True)
        text.append(name + " " * max(1, width - len(name) - len(cost)) + cost + "\n", style=tokens["ink"])
        text.append(pad)
        text.append(mark)
        text.append(" " * max(1, width - len(pad) - len(mark.plain) - len(model)) + model, style=tokens["ink-muted"])
        return text


class RunRow(Widget):
    """A stored run in a list: its name, or its id when it has none. A click opens it."""

    def __init__(self, run_id: str, label: str, **more: Any) -> None:
        super().__init__(**more)
        self.run_id, self.label = run_id, label

    def on_click(self) -> None:
        self.app.command(f"/resume {self.run_id}")

    def render(self) -> Text:
        named = self.label != self.run_id
        return Text(cut(self.label, self.size.width), style=self.app.tokens["ink" if named else "ink-muted"], no_wrap=True)


class View(Widget):
    """What every view answers to. ``rebuild`` draws it from the board; the rest keep it up to date."""

    def __init__(self, board: Board, **more: Any) -> None:
        super().__init__(**more)
        self.board = board

    def rebuild(self) -> None:
        raise NotImplementedError

    def step_added(self, step: Step) -> None:
        raise NotImplementedError

    def step_changed(self, step: Step) -> None:
        raise NotImplementedError

    def agent_changed(self, view: AgentView) -> None:
        pass

    def selection_changed(self) -> None:
        pass

    def tick(self) -> None:
        pass

    def runs_changed(self) -> None:
        """A run was named, opened or started: a view that lists the runs draws the list again."""

    def choices(self) -> list[Step]:
        """The steps the selection moves through in this view."""
        return []


class ColumnView(View):
    def compose(self) -> ComposeResult:
        yield Empty("No conversation yet")
        yield Stream(self.board)

    def sync(self) -> None:
        drawn = bool(self.board.steps)
        self.query_one(Stream).display = drawn
        self.query_one(Empty).display = not drawn

    def rebuild(self) -> None:
        self.query_one(Stream).rebuild(None)
        self.sync()

    def step_added(self, step: Step) -> None:
        self.query_one(Stream).add(step)
        self.sync()

    def step_changed(self, step: Step) -> None:
        self.query_one(Stream).change(step)

    def agent_changed(self, view: AgentView) -> None:
        self.query_one(Stream).renamed()


class PanesView(View):
    def compose(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="side"):
                yield Head("AGENTS", classes="head")
                yield Rule(classes="rule")
                yield Empty("No agents yet", classes="no-agents")
                with VerticalScroll(classes="cards") as cards:
                    cards.can_focus = False
                yield Head("RUNS", classes="head")
                yield Rule(classes="rule")
                yield Vertical(classes="runs")
            with Vertical(classes="centre"):
                yield Head("", classes="head talk")
                yield Rule(classes="rule")
                yield Empty("No steps yet", classes="no-steps")
                yield Stream(self.board, plain=True, clip=CLIP)
            yield Detail(self.board, meters=True, classes="dock")

    def sync(self) -> None:
        agents, steps = bool(self.board.agents), bool(self.board.steps)
        self.query_one(".cards").display = agents
        self.query_one(".no-agents").display = not agents
        self.query_one(Stream).display = steps
        self.query_one(".no-steps").display = not steps

    def rebuild(self) -> None:
        cards = self.query_one(".cards", VerticalScroll)
        cards.remove_children()
        cards.mount(*[AgentCard(self.board, view, classes="card") for view in self.board.agents.values()])
        self.runs_changed()
        self.selection_changed(full=True)

    def runs_changed(self) -> None:
        runs = self.query_one(".runs", Vertical)
        runs.remove_children()
        open_ = self.board.run_dir.name if self.board.run_dir else ""
        rows = [RunRow(run_id, label, classes="row selected" if run_id == open_ else "row") for run_id, label in self.app.recent_runs()]
        runs.mount(*(rows or [Empty("No runs yet")]))

    def selection_changed(self, full: bool = False) -> None:
        app, stream = self.app, self.query_one(Stream)
        focus = app.focus_agent
        for card in self.query(AgentCard):
            card.set_class(card.view.id == focus, "selected")
        view = self.board.agents.get(focus)
        self.query_one(".talk", Head).set(name_of(self.board, focus).upper() if view else "", view.task if view else "")
        if full or stream.agent_id != focus:
            stream.rebuild(focus)
        stream.mark(app.selected if app.selected is not None and app.selected.agent == focus else None)
        self.query_one(Detail).show(app.selected)
        self.query_one(Meters).refresh()
        self.sync()

    def step_added(self, step: Step) -> None:
        self.query_one(Stream).add(step)
        self.sync()

    def step_changed(self, step: Step) -> None:
        self.query_one(Stream).change(step)
        if step is self.app.selected:
            self.query_one(Detail).show(step)

    def agent_changed(self, view: AgentView) -> None:
        cards = {card.view.id: card for card in self.query(AgentCard)}
        if view.id in cards:
            cards[view.id].refresh()
        else:
            self.query_one(".cards", VerticalScroll).mount(AgentCard(self.board, view, classes="card"))
        self.sync()
        if view.id == self.app.focus_agent:
            self.query_one(".talk", Head).set(name_of(self.board, view.id).upper(), view.task)

    def tick(self) -> None:
        self.query_one(Meters).refresh()

    def choices(self) -> list[Step]:
        view = self.board.agents.get(self.app.focus_agent)
        return [step for step in view.steps if step.kind != "user"] if view else []


class Totals(Widget):
    """The run in one band: what it is, how long, how much, and the spend over time."""

    def __init__(self, board: Board, **more: Any) -> None:
        super().__init__(**more)
        self.board = board

    def render(self) -> Text:
        app, board, width = self.app, self.board, self.size.width
        tokens = app.tokens
        cap = app.loaded.policy.budget.dollars
        cells = [
            ("RUN", app.run_id or "no run", app.cwd.name),
            ("ELAPSED", elapsed(app.elapsed()), "from " + time.strftime("%H:%M", time.localtime(board.started)) if board.started else ""),
            ("SPENT", money(board.total), f"of {money(cap)}" if cap else "no cap"),
            ("STEPS", number(sum(view.calls for view in board.agents.values())), f"{len(board.agents)} agent{'' if len(board.agents) == 1 else 's'}"),
        ]
        widths = [max(len(part) for part in cell) + 3 for cell in cells]
        room = width - sum(widths) - 2
        rows = [Text(no_wrap=True), Text(no_wrap=True), Text(no_wrap=True)]
        for cell, size in zip(cells, widths):
            for row, part, tone in zip(rows, cell, ("ink-muted", "ink", "ink-muted")):
                row.append(part.ljust(size), style=tokens[tone])
        room = min(room, CHART)
        if room >= 16 and len(board.spend) > 1:
            low, high = self.chart(room)
            span = f"{time.strftime('%H:%M', time.localtime(board.started))} → {time.strftime('%H:%M', time.localtime(self.until()))}"
            rows[0].append("  SPEND" + span.rjust(room - 5), style=tokens["ink-muted"])
            rows[1].append("  " + high, style=tokens["ink-muted"])
            rows[2].append("  " + low, style=tokens["ink-muted"])
        return Text("\n").join(rows)

    def until(self) -> float:
        """Where the chart ends: now while the run works, its last spend once it has stopped."""
        last = self.board.spend[-1][0]
        return max(time.time(), last) if self.app.state == "working" else last

    def chart(self, width: int) -> tuple[str, str]:
        """Spend so far as an area two rows tall, eight levels to a row."""
        board = self.board
        start, end = board.started, self.until()
        peak = board.spend[-1][1] or 1.0
        low, high, at, spent = "", "", 0, 0.0
        for column in range(width):
            until = start + (end - start) * (column + 1) / width
            while at < len(board.spend) and board.spend[at][0] <= until:
                spent = board.spend[at][1]
                at += 1
            level = max(1, round(spent / peak * 16)) if spent else 0
            low += BARS[min(8, level)]
            high += BARS[max(0, level - 8)]
        return low, high


class FleetColumn(Vertical):
    def __init__(self, board: Board, view: AgentView, **more: Any) -> None:
        super().__init__(**more)
        self.board, self.view = board, view

    def compose(self) -> ComposeResult:
        yield FleetHead(self.board, self.view)
        yield Rule(classes="rule")
        yield Stream(self.board, self.view.id, plain=True)

    def on_click(self) -> None:
        self.post_message(AgentPicked(self.view.id))


class FleetHead(Widget):
    def __init__(self, board: Board, view: AgentView, **more: Any) -> None:
        super().__init__(**more)
        self.board, self.view = board, view

    def render(self) -> Text:
        app, view, width = self.app, self.view, self.size.width
        tokens = app.tokens
        tone = tokens["ink" if view.id == app.focus_agent else "ink-muted"]
        mark = badge(view.state, tokens)
        name = cut(name_of(self.board, view.id), width - len(mark.plain) - 1)
        model, cost = cut(app.model_of(view.id, effort=True), width - 10), money(view.cost)
        steps = f"{view.calls} step{'' if view.calls == 1 else 's'}"
        limit = app.compact_limit(view.id)
        context = f"{number(view.context)}/{number(limit)}" if limit else number(view.context)
        text = Text(no_wrap=True)
        text.append(name + " " * max(1, width - len(name) - len(mark.plain)), style=tone)
        text.append(mark)
        text.append("\n" + model + " " * max(1, width - len(model) - len(cost)), style=tokens["ink-muted"])
        text.append(cost, style=tone)
        text.append("\n" + steps + " " * max(1, width - len(steps) - len(context)) + context, style=tokens["ink-muted"])
        return text


class FleetView(View):
    """The root, every agent still working, and the last ones to end while there is room for them."""

    ROOM = 4

    def compose(self) -> ComposeResult:
        yield Totals(self.board, classes="totals")
        yield Empty("No agents yet")
        scroll = HorizontalScroll(classes="fleet")
        scroll.can_focus = False
        yield scroll

    def sync(self) -> None:
        agents = bool(self.board.agents)
        self.query_one(".fleet").display = agents
        self.query_one(Empty).display = not agents

    def wanted(self) -> list[str]:
        views = list(self.board.agents.values())
        live = [view.id for view in views if view.id == ROOT or view.state in LIVE]
        done = [view.id for view in reversed(views) if view.id not in live]
        keep = set(live) | set(done[: max(0, self.ROOM - len(live))])
        return [view.id for view in views if view.id in keep]

    def rebuild(self) -> None:
        fleet = self.query_one(".fleet", HorizontalScroll)
        fleet.remove_children()
        columns = [FleetColumn(self.board, self.board.agents[agent_id], classes="lane") for agent_id in self.wanted()]
        fleet.mount(*columns)
        self.shown = self.wanted()
        self.sync()
        self.call_after_refresh(self.fill)

    def lanes(self, agent_id: str | None = None) -> list[Stream]:
        """The conversations on screen. A lane mounted a moment ago has none yet: ``fill`` draws it whole."""
        columns = [column for column in self.query(FleetColumn) if agent_id in (None, column.view.id)]
        return [stream for column in columns for stream in column.query(Stream)]

    def fill(self) -> None:
        for stream in self.lanes():
            stream.rebuild(stream.agent_id)

    def step_added(self, step: Step) -> None:
        for stream in self.lanes(step.agent):
            stream.add(step)

    def step_changed(self, step: Step) -> None:
        for stream in self.lanes(step.agent):
            stream.change(step)

    def agent_changed(self, view: AgentView) -> None:
        if self.wanted() != getattr(self, "shown", []):
            self.rebuild()
            return
        for head in self.query(FleetHead):
            if head.view.id == view.id:
                head.refresh()

    def selection_changed(self) -> None:
        for head in self.query(FleetHead):
            head.refresh()

    def tick(self) -> None:
        self.query_one(Totals).refresh()


COLUMNS = (("TIME", 5, False), ("AGENT", 8, False), ("#", 4, True), ("ACTION", 0, False), ("RESULT", 14, False), ("DURATION", 8, True), ("COST", 8, True))
"""Name, width and whether it is a figure, set to the right. ``ACTION`` takes the room that is left."""


def ledger_cells(width: int, cells: list[tuple[str, str]], several: bool) -> Text:
    """One row of the ledger: every cell cut or padded to its column. A run of one agent has no AGENT column."""
    pairs = [(column, cell) for column, cell in zip(COLUMNS, cells) if several or column[0] != "AGENT"]
    fixed = sum(size for (_, size, _), _ in pairs) + 2 * (len(pairs) - 1)
    text = Text(no_wrap=True)
    for (_, size, right), (value, style) in pairs:
        size = size or max(10, width - fixed)
        value = cut(value, size)
        pad = " " * (size - cell_len(value))
        text.append(pad if right else "")
        text.append(value, style=style)
        text.append(("" if right else pad) + "  ")
    text.right_crop(2)
    return text


class LedgerHead(Widget):
    def render(self) -> Text:
        muted = self.app.tokens["ink-muted"]
        return ledger_cells(self.size.width, [(name, muted) for name, _, _ in COLUMNS], len(self.app.board.agents) > 1)


class Row(Widget):
    def __init__(self, board: Board, step: Step, **more: Any) -> None:
        super().__init__(**more)
        self.board, self.step = board, step

    def on_click(self) -> None:
        self.post_message(StepPicked(self.step))

    def render(self) -> Text:
        tokens, step = self.app.tokens, self.step
        ink, muted = tokens["ink"], tokens["ink-muted"]
        first = brief(step.text.strip().splitlines()[0]) if step.kind == "tool" and step.text.strip() else headline(step.text)
        action = {"user": "> " + first, "question": "◆ " + first, "note": "! " + first}.get(step.kind, first)
        result, tone = step.result, muted
        took = seconds(step.seconds) if step.seconds is not None else ""
        if step.kind == "tool" and step.result == "running":
            tone, took = tokens["tide"], ticking(self.board.now() - step.ts)
        elif step.job and step.result.endswith("running"):
            tone = tokens["sun"]
        elif step.kind == "question" and step.result == "waiting":
            result, tone = badge("waiting", tokens).plain, str(badge("waiting", tokens).style)
        elif step.kind == "end":
            result, tone = badge(step.result, tokens).plain, str(badge(step.result, tokens).style)
        elif step.error:
            tone = tokens["down"]
        return ledger_cells(self.size.width, [
            (time.strftime("%H:%M", time.localtime(step.ts)), muted),
            (name_of(self.board, step.agent), muted),
            (str(step.n), muted),
            (action, ink if step.kind in ("user", "text", "question", "end") else muted),
            (result, tone),
            (took, muted),
            (money(step.cost) if step.cost else "", ink),
        ], len(self.board.agents) > 1)


class LedgerView(View):
    def compose(self) -> ComposeResult:
        with Horizontal():
            with Vertical(classes="table"):
                yield LedgerHead(classes="head")
                yield Rule(classes="rule")
                yield Empty("No steps yet")
                with VerticalScroll(classes="rows") as rows:
                    rows.can_focus = False
            yield Detail(self.board, classes="dock wide")

    def sync(self) -> None:
        drawn = bool(self.board.steps)
        self.query_one(".rows").display = drawn
        self.query_one(Empty).display = not drawn

    def rebuild(self) -> None:
        rows = self.query_one(".rows", VerticalScroll)
        rows.remove_children()
        self.rows = {step.n: Row(self.board, step, classes="row") for step in self.board.steps[-SHOWN:]}
        rows.mount(*self.rows.values())
        rows.scroll_end(animate=False)
        self.sync()
        self.selection_changed()

    def step_added(self, step: Step) -> None:
        rows = self.query_one(".rows", VerticalScroll)
        if len(self.rows) >= SHOWN:
            self.rows.pop(min(self.rows)).remove()
        self.rows[step.n] = Row(self.board, step, classes="row")
        rows.mount(self.rows[step.n])
        self.sync()
        if self.app.follow:
            rows.scroll_end(animate=False)

    def step_changed(self, step: Step) -> None:
        if step.n in self.rows:
            self.rows[step.n].refresh()
        if step is self.app.selected:
            self.query_one(Detail).show(step)

    def agent_changed(self, view: AgentView) -> None:
        """The AGENT column appears with the second agent: every row is then drawn again."""
        several = len(self.board.agents) > 1
        if several != getattr(self, "several", False):
            self.several = several
            for widget in (*self.query(Row), *self.query(LedgerHead)):
                widget.refresh()

    def selection_changed(self) -> None:
        chosen = self.app.selected
        for number_, row in getattr(self, "rows", {}).items():
            row.set_class(chosen is not None and number_ == chosen.n, "selected")
        if chosen is not None and chosen.n in self.rows:
            self.rows[chosen.n].scroll_visible(animate=False)
        self.query_one(Detail).show(chosen)

    def choices(self) -> list[Step]:
        return self.board.steps
