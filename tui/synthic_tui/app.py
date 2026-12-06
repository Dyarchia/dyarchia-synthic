"""The terminal interface of Synthic: four views of one run, a message box and a status line.

The message box always has the keyboard. Under it one status line holds all the chrome: the tabs that choose
how the run is drawn (``Column``, ``Panes``, ``Fleet``, ``Ledger``) and then the state of the run. A line that
starts with ``/`` is a command and never reaches the model; anything else is a task, or a message to the agent
in focus.

It sits on ``synthic.agents.Runtime`` the same way the command line does. The engine knows nothing about
it: this package reads the output callback, the ledger and the journal, and calls the four controls of the
runtime (``stop``, ``add``, ``redirect``, ``answer``). The runtime runs on the event loop of the
application, so its output callback may touch widgets directly.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Click, Key
from textual.widgets import ContentSwitcher, Input, OptionList, Static
from textual.widgets.option_list import Option

from synthic import __version__
from synthic.agents import Runtime, allowance_of
from synthic.cli import clock, short, summarize
from synthic.journal import NAME_LIMIT, agents_in, is_alive, list_runs, read_records, rename_run, run_name
from synthic.loop import Question
from synthic.policy import LoadedPolicy, deep_merge
from synthic.transcript import markdown
from synthic.types import Provider

from .board import LIVE, ROOT, Board, Step, ticking
from .theme import THEMES, elapsed, money, number, register
from .views import VIEWS, AgentPicked, ColumnView, FleetView, LedgerView, PanesView, StepPicked, View, badge, name_of

Load = Callable[[dict[str, Any] | None], LoadedPolicy]

COMMANDS = {
    "help": "show the commands and the keys",
    "clear": "start a new conversation",
    "resume": "open an earlier session and continue it",
    "rename": "give this session a name",
    "model": "choose the model of the next tasks",
    "effort": "choose the effort of the next tasks",
    "instructions": "show or switch the repo instruction files",
    "view": "choose how the session is drawn",
    "stop": "stop the work in progress",
    "redirect": "stop the current step, give a new direction",
    "answer": "answer an open question",
    "context": "show how full the context is",
    "cost": "show what this session has spent",
    "export": "save this session as a Markdown file",
    "exit": "leave Synthic",
}
USAGE = {
    "rename": "<name>",
    "instructions": "[on|off]",
    "view": "[column|panes|fleet|ledger]",
    "redirect": "<text>",
    "answer": "[id] <text>",
    "export": "[file]",
}
"""What a command takes after its name. The menu shows the short description alone; the help adds this."""
ALIASES = {"new": "clear", "reset": "clear", "continue": "resume", "runs": "resume", "quit": "exit"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
PICKERS = ("resume", "model", "effort", "view")
PLACEHOLDER = "Write a task and press Enter, or / for commands"
LEAVE_WORDS = ("exit", "quit")
HELP_KEYS = (
    ("Enter", "send the message, or answer the open question"),
    ("Tab", "complete a command; Up and Down recall a sent message"),
    ("Ctrl+T", "change the view; Shift+Up and Down change the agent in focus"),
    ("Ctrl+Up", "move the selected step; Ctrl+Down moves it back"),
    ("Esc", "interrupt the work, or close a menu or this list"),
    ("Ctrl+C", "clear the box, close a menu, stop the work; twice leaves"),
    ("Ctrl+D", "like Ctrl+C on an empty box; with text it deletes a char"),
)
SCROLL_KEYS = ("up", "down", "pageup", "pagedown")
RUNS_SHOWN = 30
QUIT_WINDOW = 2.0
QUIT_GRACE = 3.0
HELP_CHROME = 10
TABS_WIDTH = sum(len(label) + 2 for label in VIEWS.values()) + len(VIEWS)
"""Columns the tabs take in the status line: each label with a space on both sides, and one space after it."""
PAGE_MARGIN = 4
"""Columns the screen keeps free on both sides of the page."""
STATUS_DROPS = ("run", "title", "steps", "context", "model", "name", "cost", "jobs", "waiting")
NAME_SHOWN = 28
"""Columns of the name of a run the status line shows."""
"""The order in which the status line gives up its items when the window is narrow. The state is never given up.
``title`` is how the first message begins, shown for a session without a name; ``name`` is one a person gave."""


def last_line(path: Path) -> str:
    """The last non-empty line of a command's output file, read from its end; empty when there is none yet."""
    try:
        with open(path, "rb") as source:
            source.seek(0, os.SEEK_END)
            source.seek(max(0, source.tell() - 2048))
            data = source.read()
    except OSError:
        return ""
    lines = data.decode("utf-8", "replace").splitlines()
    return next((line.strip() for line in reversed(lines) if line.strip()), "")


def state_file() -> Path:
    """Where the interface remembers the view last used. It is not policy: nothing here binds an agent."""
    raw = os.environ.get("SYNTHIC_HOME")
    return (Path(raw) if raw else Path.home()) / ".synthic" / "tui.json"


def shown(path: Path, width: int = 0) -> str:
    """``path`` with the home folder written as ``~``. When it is wider than ``width`` its start gives way, at a
    separator, to an ellipsis."""
    try:
        text = str(Path("~") / path.relative_to(Path.home()))
    except ValueError:
        text = str(path)
    if width <= 0 or len(text) <= width:
        return text
    tail = text[len(text) - (width - 1):]
    cut = min((tail.find(sep) for sep in ("\\", "/") if sep in tail), default=-1)
    return "…" + (tail[cut:] if cut >= 0 else tail)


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


def model_name(model_id: str, alias: str) -> str:
    """``claude-opus-5-5`` and ``claude-3-5-sonnet-20241022`` as ``Opus 5.5`` and ``Sonnet 3.5``: the family and
    the version, without the date of the snapshot. A model of another maker keeps the alias the policy gives it."""
    words = model_id.split("-")
    if words[0] != "claude":
        return alias
    family = [word for word in words[1:] if word.isalpha()]
    version = [word for word in words[1:] if word.isdigit() and len(word) < 3]
    return " ".join([*(word.capitalize() for word in family), ".".join(version)]).strip() or alias


def usage(name: str) -> str:
    """How a command is written, in full: ``/answer [id] <text>``."""
    return f"/{name} {USAGE[name]}" if name in USAGE else f"/{name}"


def menu_row(name: str, tokens: dict[str, str]) -> Text:
    """A command in the menu: its name, what it does, and in faint ink the other words that mean it."""
    row = Text(f"/{name:<13} {COMMANDS[name]}", no_wrap=True)
    other = ", ".join(alias for alias, target in ALIASES.items() if target == name)
    if other:
        row.append(f"  {other}", style=tokens["ink-faint"])
    return row


def remembered() -> str:
    try:
        view = json.loads(state_file().read_text(encoding="utf-8")).get("view")
    except (OSError, ValueError, AttributeError):
        return "column"
    return view if view in VIEWS else "column"


class Tab(Static):
    """One view in the status line; a click chooses it."""

    def __init__(self, key: str) -> None:
        super().__init__(VIEWS[key], classes="tab", id=f"tab-{key}")
        self.key = key

    def on_click(self, event: Click) -> None:
        event.stop()
        self.app.show_view(self.key)


class Notice(VerticalScroll):
    """The scrolling part of the notice box: the app is told whenever it moves, to redraw the scroll cue."""

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self.is_attached:
            self.app.refresh_cue()


class SynthicApp(App[None]):
    TITLE = "Synthic"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { layout: vertical; background: $background; color: $ink; padding: 1 2 0 2; overflow: hidden; }
    Static, Rule, VerticalScroll, HorizontalScroll, Vertical, Horizontal { background: transparent; }
    VerticalScroll { scrollbar-size-vertical: 1; }
    HorizontalScroll { scrollbar-size-horizontal: 1; }

    .tab { width: auto; margin-right: 1; padding: 0 1; color: $ink-muted; }
    .tab:hover { color: $ink; background: $ground-hover; }
    .tab.active { color: $accent; text-style: bold; background: $ground-selected; }
    #stats { width: 1fr; }
    .empty { height: 1; color: $ink-faint; text-wrap: nowrap; text-overflow: ellipsis; }
    #views { height: 1fr; min-height: 3; }
    #views.veiled { opacity: 45%; }
    View { height: 1fr; }

    .head { height: 1; }
    .rule { height: 1; margin: 0; color: $hairline; }
    .entry { height: auto; }
    .entry.gap { margin-top: 1; }
    .entry.user { background: $ground-raised; }
    .entry.tool { text-wrap: nowrap; text-overflow: ellipsis; }
    .lane .entry.tool, .centre .entry.tool { height: 1; }
    .entry.selected, .row.selected, .card.selected { background: $ground-selected; }

    .side { width: 24; margin-right: 2; }
    .card { height: 2; margin-bottom: 1; }
    .centre { width: 1fr; }
    .dock { width: 36%; min-width: 34; max-width: 104; margin-left: 2; }
    .dock.wide { width: 34%; min-width: 36; }
    .detail-body { height: 1fr; }
    .detail-text { height: auto; }
    Meters { height: 6; margin-top: 1; max-width: 48; }

    .totals { height: 3; margin-bottom: 1; }
    .fleet { height: 1fr; }
    .lane { width: 1fr; min-width: 26; margin-right: 2; }
    .lane:last-child { margin-right: 0; }
    FleetHead { height: 3; }

    .table { width: 1fr; }
    .rows { height: 1fr; }
    .row { height: 1; }

    #roster { height: 1; margin-top: 1; display: none; }
    #ask { height: auto; max-height: 8; margin-top: 1; display: none; }
    #notice { height: auto; margin-top: 1; display: none; }
    #notice.help { background: $ground-raised; padding: 0 1; }
    #notice-scroll { height: auto; max-height: 35vh; }
    #notice-text { height: auto; color: $ink-muted; }
    #notice.bad #notice-text { color: $down; }
    #notice-more { height: 1; color: $ink-faint; display: none; }
    #menu {
        height: auto; max-height: 12; max-width: 96; margin-top: 1; padding: 0 1; display: none;
        background: $ground-raised; border: none;
    }
    #menu.commands { max-width: 72; }
    #menu > .option-list--option-highlighted { background: $ground-selected; color: $ink; text-style: none; }
    #entry { height: 2; margin-top: 1; border-bottom: solid $line-control; }
    #entry.under { margin-top: 0; }
    #prompt { width: auto; color: $ink-muted; }
    #box, #box:focus { width: 1fr; height: 1; padding: 0; border: none; background: transparent; }
    #box > .input--placeholder, #box > .input--suggestion { color: $ink-faint; }
    #status { height: 1; }
    """
    BINDINGS = [
        Binding("ctrl+c", "leave", show=False, priority=True),
        Binding("ctrl+d", "eof", show=False, priority=True),
        Binding("tab", "complete", show=False, priority=True),
        Binding("ctrl+t", "next_view", show=False, priority=True),
        Binding("shift+down", "agent(1)", show=False, priority=True),
        Binding("shift+up", "agent(-1)", show=False, priority=True),
        Binding("ctrl+down", "step(1)", show=False, priority=True),
        Binding("ctrl+up", "step(-1)", show=False, priority=True),
        Binding("escape", "interrupt", show=False),
    ]

    def __init__(self, cwd: Path, load: Load, factory: Callable[[], Provider] | None = None, task: str = "") -> None:
        super().__init__()
        register(self)
        self.theme = "synthic-space"
        self.cwd = cwd
        self.load = load
        self.factory = factory
        self.first_task = task
        self.extra: dict[str, Any] = {}
        self.loaded = load(None)
        self.board = Board()
        self.board.listen(self.board_event)
        self.runtime: Runtime | None = None
        self.job: asyncio.Task[Any] | None = None
        self.run_id: str | None = None
        self.state = "idle"
        self.started = 0.0
        self.view_key = remembered()
        self.focus_agent = ROOT
        self.selected: Step | None = None
        self.follow = True
        self.transcript: list[str] = []
        self.sent: list[str] = []
        self.recall = 0
        self.menu_mode: str | None = None
        self.options: list[tuple[str, Any]] = []
        self.leave_at = 0.0
        self.leave_key = ""
        self.leaving = False
        self.help_open = False
        self.label = ""
        self.roster = ""
        """The name of the open run, or the one waiting for the run the next message starts."""

    @property
    def tokens(self) -> dict[str, str]:
        return THEMES.get(self.theme, THEMES["synthic-space"])

    def compose(self) -> ComposeResult:
        with ContentSwitcher(initial=self.view_key, id="views"):
            yield ColumnView(self.board, id="column")
            yield PanesView(self.board, id="panes")
            yield FleetView(self.board, id="fleet")
            yield LedgerView(self.board, id="ledger")
        yield Static("", id="roster")
        yield Static("", id="ask")
        with Vertical(id="notice"):
            with Notice(id="notice-scroll") as scroll:
                scroll.can_focus = False
                yield Static("", id="notice-text")
            yield Static("", id="notice-more")
        menu = OptionList(id="menu")
        menu.can_focus = False
        yield menu
        with Horizontal(id="entry"):
            yield Static("> ", id="prompt")
            yield Input(placeholder=PLACEHOLDER, id="box")
        with Horizontal(id="status"):
            for key in VIEWS:
                yield Tab(key)
            yield Static("", id="stats")

    def on_mount(self) -> None:
        self.show_view(self.view_key, remember=False)
        self.say(self.identity())
        self.refresh_status()
        self.paint_terminal(True)
        self.set_interval(1.0, self.tick)
        self.query_one("#box", Input).focus()
        if self.first_task:
            self.begin(self.first_task)

    def paint_terminal(self, on: bool) -> None:
        """Ask the terminal to use the ground as its own background (OSC 11) and give it back on leaving (OSC 111).

        A window whose size is not a whole number of cells keeps a margin the application cannot draw in; it is
        painted with the terminal's background, which is how a darker band appears at the right and bottom edges.
        Terminals that do not know the sequence ignore it.
        """
        if self._driver is not None:
            self._driver.write(f"\x1b]11;{self.tokens['ground']}\x1b\\" if on else "\x1b]111\x1b\\")

    def on_unmount(self) -> None:
        self.paint_terminal(False)

    def identity(self) -> Text:
        """What the screen says about itself, once: the name and version, and where it works."""
        return Text.assemble(("Synthic", self.tokens["ink"]), f" {__version__}\n", shown(self.cwd, self.size.width - PAGE_MARGIN))

    """The views."""

    def current(self) -> View:
        return self.query_one(f"#{self.view_key}", View)

    def show_view(self, key: str, remember: bool = True) -> None:
        self.view_key = key
        self.query_one("#views", ContentSwitcher).current = key
        for tab in self.query(Tab):
            tab.set_class(tab.key == key, "active")
        self.current().rebuild()
        self.current().selection_changed()
        if remember:
            try:
                state_file().parent.mkdir(parents=True, exist_ok=True)
                state_file().write_text(json.dumps({"view": key}), encoding="utf-8")
            except OSError:
                pass
        self.query_one("#box", Input).focus()

    def board_event(self, event: str, subject: Any) -> None:
        """Draw a change of the board. Drawing never ends a run: an error here is shown and the run goes on."""
        if not self.is_mounted:
            return
        try:
            self.draw_event(event, subject)
        except Exception as error:
            self.drawing_failed(error)

    def drawing_failed(self, error: Exception) -> None:
        if not self.is_running:
            return
        self.say(f"The {VIEWS[self.view_key]} view could not draw a change ({type(error).__name__}: {error}). The work goes on.", "bad")

    def draw_event(self, event: str, subject: Any) -> None:
        view = self.current()
        match event:
            case "reset":
                self.selected, self.follow, self.focus_agent = None, True, ROOT
                view.rebuild()
            case "step":
                view.step_added(subject)
                if self.follow and subject.kind != "user":
                    self.select(subject, follow=True)
            case "change":
                view.step_changed(subject)
            case "agent":
                view.agent_changed(subject)
                self.refresh_prompt()
                self.refresh_ask()

    def select(self, step: Step | None, follow: bool = False) -> None:
        self.selected, self.follow = step, follow
        self.current().selection_changed()

    def on_step_picked(self, event: StepPicked) -> None:
        newest = bool(self.board.steps) and event.step is self.board.steps[-1]
        self.select(event.step, follow=newest)

    def on_agent_picked(self, event: AgentPicked) -> None:
        self.focus_on(event.agent_id)

    def focus_on(self, agent_id: str) -> None:
        self.focus_agent = agent_id
        steps = self.board.agent(agent_id).steps
        self.selected, self.follow = (steps[-1] if steps else None), True
        self.current().selection_changed()
        self.refresh_prompt()
        self.refresh_status()

    def action_next_view(self) -> None:
        keys = list(VIEWS)
        self.show_view(keys[(keys.index(self.view_key) + 1) % len(keys)])

    def action_agent(self, way: int) -> None:
        ids = list(self.board.agents)
        if len(ids) > 1:
            self.focus_on(ids[(ids.index(self.focus_agent) + way) % len(ids)])

    def action_step(self, way: int) -> None:
        steps = self.current().choices()
        if not steps:
            return
        at = steps.index(self.selected) if self.selected in steps else len(steps) - 1
        at = max(0, min(len(steps) - 1, at + way))
        self.select(steps[at], follow=at == len(steps) - 1)

    def model_of(self, agent_id: str, effort: bool = False) -> str:
        """The model of an agent as a person names it, and with ``effort`` the effort its role sets."""
        policy = self.loaded.policy
        view = self.board.agents.get(agent_id)
        role = policy.roles.get(view.role if view and view.role else policy.initial_role)
        if role is None:
            return ""
        spec = policy.models.get(role.model)
        name = model_name(spec.id, str(role.model)) if spec else str(role.model)
        return f"{name} - {role.effort}" if effort and role.effort else name

    def elapsed(self) -> float:
        if self.state == "working":
            return time.monotonic() - self.started
        steps = self.board.steps
        return steps[-1].ts - steps[0].ts if steps else 0.0

    def gauges(self) -> list[tuple[str, float, float, str]]:
        """Context of the agent in focus against the size it compacts at, and spend against the budget."""
        policy = self.loaded.policy
        view = self.board.agents.get(self.focus_agent)
        used = view.context if view else 0
        limit = self.compact_limit(self.focus_agent)
        cap = policy.budget.dollars or 0.0
        spent = self.board.total
        return [
            ("CONTEXT", used, limit, f"{number(used)} of {number(limit)}" if limit else number(used)),
            ("BUDGET", spent, cap, f"{money(spent)} of {money(cap)}" if cap else money(spent)),
        ]

    def compact_limit(self, agent_id: str) -> int:
        policy = self.loaded.policy
        view = self.board.agents.get(agent_id)
        role = policy.roles.get(view.role if view and view.role else policy.initial_role)
        spec = policy.models.get(role.model) if role else None
        if spec is None:
            return 0
        window = spec.context_window
        agent = self.live_agent(agent_id)
        if agent is not None:
            window = agent.context.compaction_window(spec)
        return round(policy.context.compact_at * window)

    def live_agent(self, agent_id: str) -> Any:
        if self.runtime is None:
            return None
        try:
            return self.runtime._agent(agent_id)
        except KeyError:
            return None

    """What the interface says: the answer to a command, shown above the message box until the next one."""

    def say(self, line: str | Text, style: str = "", scrollable: bool = False) -> None:
        """Show ``line`` above the message box. A ``scrollable`` one (the help) may fill the screen and takes the
        scroll keys while it is open."""
        self.transcript.append(str(line))
        notice = self.query_one("#notice")
        self.query_one("#notice-text", Static).update(Text(line) if isinstance(line, str) else line)
        notice.set_class(style == "bad", "bad")
        self.help_open = scrollable
        notice.set_class(scrollable, "help")
        notice.display = True
        self.query_one("#notice-scroll").scroll_home(animate=False)
        self.fit_notice()

    def hush(self) -> None:
        self.help_open = False
        self.query_one("#notice").remove_class("help")
        self.query_one("#notice").display = False
        self.query_one("#notice-more").display = False

    def fit_notice(self) -> None:
        """Let an open help use every row the rest of the screen can spare, and no more."""
        scroll = self.query_one("#notice-scroll")
        if self.help_open:
            above = [widget for widget in (self.query_one("#ask"), self.query_one("#roster")) if widget.display]
            taken = HELP_CHROME + sum(widget.outer_size.height for widget in above)
            scroll.styles.max_height = max(3, self.size.height - taken)
        else:
            scroll.styles.max_height = None
        self.call_after_refresh(self.refresh_cue)

    def refresh_cue(self) -> None:
        """Tell the reader that the help goes on below, or that its end is reached."""
        cue = self.query_one("#notice-more", Static)
        scroll = self.query_one("#notice-scroll", VerticalScroll)
        cue.display = self.help_open and scroll.max_scroll_y > 0
        if cue.display:
            if scroll.max_scroll_y - scroll.scroll_y >= 1:
                text = "▼ more below: Up, Down, PageUp, PageDown or the wheel scroll, Esc closes"
            else:
                text = "▲ end of the list, Esc closes"
            cue.update(text)

    def on_resize(self) -> None:
        if self.help_open:
            self.fit_notice()
        self.refresh_status()

    def engine_output(self, agent_id: str, kind: str, text: str) -> None:
        """The output callback of the runtime."""
        self.board.feed(agent_id, kind, text)
        try:
            self.measure(agent_id)
            self.refresh_ask()
            self.refresh_status()
        except Exception as error:
            self.drawing_failed(error)

    def measure(self, agent_id: str) -> None:
        runtime = self.runtime
        if runtime is None:
            return
        usage = runtime.ledger.per_agent.get(allowance_of(agent_id))
        agent = self.live_agent(agent_id)
        view = self.board.agent(agent_id)
        handle = runtime.handles.get(agent_id)
        if handle is not None:
            view.parent, view.task = handle.parent.id, view.task or handle.task
            view.depth = self.board.agent(handle.parent.id).depth + 1
        self.board.measure(
            agent_id,
            usage.cost_usd if usage else view.cost,
            agent.steps if agent is not None else view.calls,
            agent.context.last_prompt_tokens if agent is not None else view.context,
        )

    """Runs."""

    def begin(self, text: str) -> None:
        """Start a run with ``text``, or continue the open one with it as the next message."""
        try:
            self.loaded = self.load(self.extra or None)
            self.runtime = Runtime(self.loaded, self.cwd, self.factory() if self.factory else None, run_id=self.run_id)
        except Exception as error:
            self.say(f"Cannot start: {error}", "bad")
            return
        self.runtime.on_output(self.engine_output)
        self.hush()
        if self.runtime.warnings:
            self.say("\n".join(f"! {warning}" for warning in self.runtime.warnings))
        resumed = self.run_id is not None
        self.run_id = self.runtime.run_id
        if self.label and not resumed and self.board.run_dir is None:
            rename_run(self.runtime.run_dir, self.label)
        elif not resumed:
            self.label = ""
        self.board.run_dir = self.runtime.run_dir
        self.state, self.started = "working", time.monotonic()
        self.focus_agent = ROOT
        self.refresh_prompt()
        self.board.said(text)
        self.transcript.append(f"> {text}")
        work = self.runtime.resume(text) if resumed else self.runtime.run(text)
        self.job = asyncio.create_task(self.follow_run(self.runtime, work))
        self.refresh_status()

    async def follow_run(self, runtime: Runtime, work: Any) -> None:
        try:
            result = await work
            self.state = result.status
            self.measure(ROOT)
            self.pulse()
            self.board.ended(result.status, result.summary)
        except Exception as error:
            self.state = "failed"
            self.board.ended("failed", f"{type(error).__name__}: {error}")
        finally:
            await runtime.close()
            if self.is_running:
                self.refresh_ask()
                self.refresh_prompt()
                self.refresh_status()

    def running(self) -> bool:
        return self.job is not None and not self.job.done()

    def open_run(self, run_id: str) -> None:
        """Show what a stored run did, and make the next message continue it."""
        run_dir = next((path for path in list_runs(self.loaded.policy.journal) if path.name == run_id), None)
        if run_dir is None:
            self.say(f"No session {run_id}. /resume lists them.", "bad")
            return
        self.clear()
        self.board.load(run_dir)
        self.label = run_name(run_dir)
        self.current().rebuild()
        if self.board.steps:
            self.select(self.board.steps[-1], follow=True)
        if is_alive(run_dir):
            self.say(f"Session {run_id} is working in another process: it is shown read-only.")
        else:
            self.run_id = run_id
            self.say(f"Session {self.title_of()!r} is open: your next message continues it.")
        self.refresh_status()

    def title_of(self) -> str:
        """What a person calls the open session: the name it was given, or else how its first message begins."""
        first = next((step.text for step in self.board.steps if step.kind == "user"), "")
        return self.label or short(first, NAME_SHOWN)

    def clear(self) -> None:
        self.run_id, self.runtime, self.state, self.label = None, None, "idle", ""
        self.transcript.clear()
        self.board.reset()
        self.refresh_ask()

    """The message box."""

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        mode, choice = self.menu_mode, self.highlighted()
        self.close_menu()
        if mode in PICKERS:
            if choice:
                self.pick(mode, choice)
            return
        if mode == "commands" and choice and text[1:].partition(" ")[0] not in (*COMMANDS, *ALIASES):
            text = f"/{choice}"
        if not text:
            return
        self.hush()
        self.sent.append(text)
        self.recall = len(self.sent)
        if text.startswith("/"):
            self.command(text)
        elif text in LEAVE_WORDS and not self.running():
            self.call_later(self.action_quit)
        elif self.running() and self.runtime is not None:
            if (question := self.blocking_question()) is not None:
                self.reply(self.runtime, question, text)
            else:
                self.tell_agent(text)
        else:
            self.begin(text)

    def target(self) -> str:
        """The agent a message goes to: the one in focus while it works, the root otherwise."""
        return self.focus_agent if self.live_agent(self.focus_agent) is not None else ROOT

    def blocking_question(self) -> Question | None:
        """The one open question an agent is blocked on, whose answer a plain typed message is."""
        open_ = self.runtime.questions() if self.running() and self.runtime is not None else []
        return open_[0] if len(open_) == 1 and open_[0].waiting else None

    def tell_agent(self, text: str, redirect: bool = False) -> None:
        assert self.runtime is not None
        agent_id = self.target()
        try:
            (self.runtime.redirect if redirect else self.runtime.add)(text, agent_id)
        except KeyError as error:
            self.say(str(error.args[0]), "bad")
            return
        self.board.said(text, agent_id, "redirect" if redirect else "")
        self.transcript.append(f"> {'(redirect) ' if redirect else ''}{text}")

    def command(self, line: str) -> None:
        """Run a ``/`` command. Nothing typed after a slash ever reaches the model as a task."""
        word, _, rest = line[1:].partition(" ")
        word, rest = ALIASES.get(word, word), rest.strip()
        runtime = self.runtime if self.running() else None
        match word:
            case "help":
                rows = "\n".join(
                    f"  /{name:<13} {about}" + (f": {usage(name)}" if name in USAGE else "") for name, about in COMMANDS.items()
                )
                keys = "\n".join(f"  {key:<9} {about}" for key, about in HELP_KEYS)
                self.say(f"Commands\n{rows}\n\nKeys\n{keys}", scrollable=True)
            case "exit":
                self.call_later(self.action_quit)
            case "clear" | "resume" | "model" | "effort" | "instructions" if self.running():
                self.say(f"The agent is working: /stop it before /{word}.")
            case "clear":
                self.clear()
                self.say(self.identity())
                self.refresh_status()
            case "instructions":
                self.instructions(rest)
            case "resume" | "model" | "effort" | "view" if rest:
                self.pick(word, rest)
            case "resume" | "model" | "effort" | "view":
                self.open_picker(word)
            case "rename":
                self.rename(rest)
            case "stop":
                self.stop_run()
            case "redirect" if runtime is not None and rest:
                self.tell_agent(rest, redirect=True)
            case "answer" if runtime is not None and rest:
                self.answer(runtime, rest)
            case "redirect" | "answer":
                self.say(f"/{word} works while the agent is working: {usage(word)}")
            case "cost":
                self.say(self.cost())
            case "context":
                self.say(self.context())
            case "export":
                self.export(rest)
            case _:
                self.say(f"Unknown command /{word}. /help lists the commands.", "bad")

    def rename(self, name: str) -> None:
        """``/rename <name>`` names the open run; before the first message it names the run that message starts.
        The name is a label for the lists of runs: it never reaches the model."""
        if not name:
            self.say(f"This session is called {self.label!r}. {usage('rename')} changes it." if self.label else f"Usage: {usage('rename')}")
            return
        run_dir = self.board.run_dir
        if run_dir is None:
            self.label = " ".join(name.split())[:NAME_LIMIT]
            self.say(f"The next session will be called {self.label!r}.")
        else:
            try:
                self.label = rename_run(run_dir, name)
            except OSError as error:
                self.say(f"Cannot rename the session: {error}", "bad")
                return
            self.say(f"This session is now called {self.label!r}.")
        self.refresh_status()

    def instructions(self, rest: str) -> None:
        """``/instructions`` lists the repo files that would load; ``on`` and ``off`` switch ``instructions.load_repo_files``
        the way ``/model`` switches a role: over the policy, for this session only, and read when the next run starts."""
        settings = self.loaded.policy.instructions
        if rest not in ("", "on", "off"):
            self.say("Usage: /instructions [on|off]", "bad")
            return
        if rest:
            before = self.extra
            self.extra = deep_merge(self.extra, {"instructions": {"load_repo_files": rest == "on"}})
            try:
                self.loaded = self.load(self.extra)
            except Exception as error:
                self.extra = before
                self.say(f"Cannot switch the instruction files: {error}", "bad")
                return
            settings = self.loaded.policy.instructions
            self.refresh_status()
        found = [str(self.cwd / name) for name in settings.repo_files if (self.cwd / name).is_file()]
        lines = [f"Repo instruction files are {'on' if settings.load_repo_files else 'off'}."]
        if rest:
            lines[0] = (
                f"Repo instruction files are now {rest} for this session. It applies from the next session, or after /clear: "
                "the system prompt of a session is fixed when it starts. Set instructions.load_repo_files in your policy "
                "to make it permanent."
            )
        lines.append("Found in this folder: " + (", ".join(found) if found else "none"))
        if settings.files:
            lines.append("Your own files, always loaded: " + ", ".join(settings.files))
        self.say("\n".join(lines))

    def answer(self, runtime: Runtime, rest: str) -> None:
        """``/answer id text``, or ``/answer text`` when one question is open."""
        open_ = {question.id: question for question in runtime.questions()}
        first, _, text = rest.partition(" ")
        if first in open_ and text.strip():
            question_id, text = first, text.strip()
        elif len(open_) == 1:
            question_id, text = next(iter(open_)), rest
        elif not open_:
            self.say("No question is open.")
            return
        else:
            self.say(f"Several questions are open: /answer <id> <text>, with id one of {', '.join(open_)}.")
            return
        self.reply(runtime, open_[question_id], text)

    def reply(self, runtime: Runtime, question: Question, text: str) -> None:
        """Give ``text`` to the agent that waits on ``question``."""
        try:
            runtime.answer(question.id, text)
        except KeyError as error:
            self.say(str(error.args[0]), "bad")
            return
        self.board.answered(question.id)
        self.board.said(text, question.agent_id, f"answer {question.id}")
        self.transcript.append(f"> (answer {question.id}) {text}")
        self.refresh_ask()

    def context(self) -> str:
        view = self.board.agents.get(self.focus_agent)
        limit = self.compact_limit(self.focus_agent)
        if view is None or not view.context or not limit:
            return "No context yet: this session has not started."
        policy = self.loaded.policy
        role = policy.roles.get(view.role or policy.initial_role)
        spec = policy.models[role.model]
        return (
            f"The last prompt of {name_of(self.board, view.id)} was {number(view.context)} tokens, "
            f"{view.context * 100 // limit} % of the {number(limit)} at which it compacts.\n"
            f"  The window of {spec.alias} is {number(spec.context_window)} tokens."
        )

    def export(self, name: str) -> None:
        run_dir = next((path for path in list_runs(self.loaded.policy.journal) if path.name == self.run_id), None)
        if run_dir is None:
            self.say("Nothing to export: no session is open.")
            return
        target = self.cwd / (name or f"synthic-{self.run_id}.md")
        by_agent = {agent_id: list(read_records(run_dir, agent_id)) for agent_id in sorted(agents_in(run_dir))}
        try:
            target.write_text(markdown(run_dir.name, by_agent), encoding="utf-8")
        except OSError as error:
            self.say(f"Cannot write {target}: {error}", "bad")
            return
        self.say(f"Saved {target}")

    def cost(self) -> str:
        run_dir = self.board.run_dir
        label = self.run_id or (run_dir.name if run_dir else "")
        if not label and not self.board.steps:
            return "Nothing spent: this session has not started."
        lines = [f"Session {label}: {number(sum(v.calls for v in self.board.agents.values()))} steps, {money(self.board.total)}"]
        if self.runtime is not None:
            total = self.runtime.ledger.total
            lines.append(
                f"  {number(total.input_tokens)} in, {number(total.output_tokens)} out, "
                f"{number(total.cache_read_tokens)} cache read, {number(total.cache_write_tokens)} cache write"
            )
        if len(self.board.agents) > 1:
            lines += [f"  {name_of(self.board, v.id):<16} {v.calls:>4} steps  {money(v.cost):>10}" for v in self.board.agents.values()]
        return "\n".join(lines)

    def stop_run(self) -> None:
        if self.running() and self.runtime is not None:
            self.runtime.stop()
            self.say("Interrupted: the agent is stopping.")
        else:
            self.say("Nothing is running.")

    def pick(self, mode: str, choice: str) -> None:
        """Apply a choice of ``/resume``, ``/view``, ``/model`` or ``/effort``.

        Model and effort are policy, not a wish of the agent: the choice goes over the role as a
        ``--set`` would, and the next task (or the next message to an open run) starts under it.
        """
        policy = self.loaded.policy
        if mode == "resume":
            self.open_run(choice)
            return
        if mode == "view":
            key = choice.lower()
            if key in VIEWS:
                self.show_view(key)
            else:
                self.say(f"No view {choice!r}. Use one of: {', '.join(VIEWS)}.", "bad")
            return
        if mode == "model" and choice not in policy.models:
            self.say(f"No model {choice!r}. The policy has: {', '.join(policy.models)}.", "bad")
            return
        if mode == "effort" and choice not in EFFORTS:
            self.say(f"No effort {choice!r}. Use one of: {', '.join(EFFORTS)}.", "bad")
            return
        before = self.extra
        role = {**self.extra.get("role", {}).get(policy.initial_role, {}), mode: choice}
        self.extra = deep_merge(self.extra, {"role": {policy.initial_role: role}})
        try:
            self.loaded = self.load(self.extra)
        except Exception as error:
            self.extra = before
            self.say(f"Cannot use {mode} {choice}: {error}", "bad")
            return
        self.say(f"{mode.capitalize()} is now {choice} for role {policy.initial_role}.")
        self.refresh_status()

    """The menu above the message box: command completion and the pickers."""

    def open_picker(self, mode: str) -> None:
        policy = self.loaded.policy
        match mode:
            case "resume":
                runs = [summarize(path) for path in list_runs(policy.journal)[:RUNS_SHOWN]]
                options = [(r.run_id, f"{clock(r.started, '%d/%m %H:%M')}  {r.status:<10} {short(r.label, 80)}") for r in runs]
            case "model":
                options = [(alias, f"{alias:<10} {spec.id}") for alias, spec in policy.models.items()]
            case "view":
                options = [(key, label) for key, label in VIEWS.items()]
            case _:
                options = [(effort, effort) for effort in EFFORTS]
        if not options:
            self.say("No sessions yet.")
            return
        self.query_one("#box", Input).placeholder = "Choose with Up and Down, Enter picks, Esc cancels; type to filter"
        self.open_menu(mode, options)

    def open_menu(self, mode: str, options: list[tuple[str, Any]]) -> None:
        self.menu_mode, self.options = mode, options
        self.fill_menu(options)

    def fill_menu(self, options: list[tuple[str, Any]]) -> None:
        menu = self.query_one("#menu", OptionList)
        menu.clear_options()
        menu.add_options([Option(label, id=key) for key, label in options])
        menu.display = bool(options)
        menu.set_class(self.menu_mode == "commands", "commands")
        menu.highlighted = 0 if options else None
        self.query_one("#entry").set_class(bool(options), "under")
        self.query_one("#views").set_class(bool(options), "veiled")

    def close_menu(self) -> None:
        self.menu_mode, self.options = None, []
        self.query_one("#menu", OptionList).display = False
        self.query_one("#entry").remove_class("under")
        self.query_one("#views").remove_class("veiled")
        self.query_one("#box", Input).placeholder = self.placeholder()

    def highlighted(self) -> str | None:
        menu = self.query_one("#menu", OptionList)
        if self.menu_mode is None or not menu.display or menu.highlighted is None:
            return None
        return menu.get_option_at_index(menu.highlighted).id

    def on_input_changed(self, event: Input.Changed) -> None:
        value = event.value
        if self.menu_mode in PICKERS:
            needle = value.strip().lower()
            self.fill_menu([(key, label) for key, label in self.options if needle in label.lower()])
        elif value.startswith("/") and " " not in value:
            typed = value[1:]
            names = [name for name in COMMANDS if name.startswith(typed)]
            names += [name for alias, name in ALIASES.items() if alias.startswith(typed) and name not in names]
            found = [(name, menu_row(name, self.tokens)) for name in names]
            self.menu_mode, self.options = "commands", found
            self.fill_menu(found)
        elif self.menu_mode == "commands":
            self.close_menu()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        mode, choice = self.menu_mode, event.option.id
        box = self.query_one("#box", Input)
        box.value = ""
        self.close_menu()
        if mode in PICKERS and choice:
            self.pick(mode, choice)
        elif choice:
            self.command(f"/{choice}")
        box.focus()

    def on_key(self, event: Key) -> None:
        """Up and Down move in the menu when it is open, and through the messages already sent otherwise.
        While the help is open the four scroll keys move it instead."""
        if self.help_open and event.key in SCROLL_KEYS:
            event.stop()
            scroll = self.query_one("#notice-scroll", VerticalScroll)
            {
                "up": scroll.scroll_up,
                "down": scroll.scroll_down,
                "pageup": scroll.scroll_page_up,
                "pagedown": scroll.scroll_page_down,
            }[event.key](animate=False)
            return
        if event.key not in ("up", "down"):
            return
        event.stop()
        menu = self.query_one("#menu", OptionList)
        if self.menu_mode is not None and menu.display:
            menu.action_cursor_up() if event.key == "up" else menu.action_cursor_down()
            return
        if not self.sent:
            return
        self.recall = max(0, min(len(self.sent), self.recall + (-1 if event.key == "up" else 1)))
        box = self.query_one("#box", Input)
        box.value = self.sent[self.recall] if self.recall < len(self.sent) else ""
        box.cursor_position = len(box.value)

    def action_complete(self) -> None:
        choice = self.highlighted()
        if self.menu_mode == "commands" and choice:
            box = self.query_one("#box", Input)
            box.value = f"/{choice} "
            box.cursor_position = len(box.value)

    def action_interrupt(self) -> None:
        box = self.query_one("#box", Input)
        if self.menu_mode is not None:
            box.value = ""
            self.close_menu()
        elif self.query_one("#notice").display:
            self.hush()
        elif self.running():
            self.stop_run()

    def action_leave(self) -> None:
        """Ctrl+C: clear the box, close a menu and stop a working run, and say that a second press leaves."""
        self.press_to_leave("Ctrl+C")

    def action_eof(self) -> None:
        """Ctrl+D: with text in the box it deletes the character to the right; with an empty box it is Ctrl+C
        for leaving only."""
        box = self.query_one("#box", Input)
        if box.value:
            box.action_delete_right()
        else:
            self.press_to_leave("Ctrl+D")

    def press_to_leave(self, key: str) -> None:
        """A second press of the same key within ``QUIT_WINDOW`` leaves in every state. The first one prepares it."""
        if self.leaving:
            return
        now = time.monotonic()
        if key == self.leave_key and now - self.leave_at < QUIT_WINDOW:
            self.leaving = True
            self.call_later(self.action_quit)
            return
        self.leave_key, self.leave_at = key, now
        lead = ""
        if key == "Ctrl+C":
            box = self.query_one("#box", Input)
            if self.menu_mode is not None:
                self.close_menu()
            box.value = ""
            if self.running() and self.runtime is not None:
                self.runtime.stop()
                lead = "Interrupted: the agent is stopping.\n"
        self.say(f"{lead}Press {key} again to leave.")

    async def action_quit(self) -> None:
        """Leave: a working run is stopped and given ``QUIT_GRACE`` to end, then cancelled and given as long again,
        so its shells and their children are killed before the screen is given back."""
        self.leaving = True
        job = self.job
        if self.running() and self.runtime is not None and job is not None:
            self.runtime.stop()
            await asyncio.wait([job], timeout=QUIT_GRACE)
            if not job.done():
                job.cancel()
                await asyncio.wait([job], timeout=QUIT_GRACE)
        self.exit()

    """The question bar, the prompt and the status line."""

    def refresh_ask(self) -> None:
        """An agent that waits for an answer cannot be missed: its question sits above the message box."""
        bar = self.query_one("#ask", Static)
        if self.runtime is not None:
            open_ = {question.id for question in self.runtime.questions()} if self.running() else set()
            for step in self.board.waiting():
                if step.ref not in open_:
                    self.board.answered(step.ref)
        questions = self.board.waiting()
        if not questions:
            bar.display = False
            return
        tokens = self.tokens
        text = Text()
        several = len(questions) > 1
        for at, step in enumerate(questions[:3]):
            text.append("\n" if at else "")
            text.append(badge("waiting", tokens))
            ref = f"  {step.ref}" if several else ""
            text.append(f"  {name_of(self.board, step.agent)}  {elapsed(time.time() - step.ts)}{ref}\n", style=tokens["ink-muted"])
            text.append(step.text.strip(), style=tokens["ink"])
        bar.update(text)
        bar.display = True
        if self.menu_mode is None:
            self.query_one("#box", Input).placeholder = self.placeholder()

    def refresh_prompt(self) -> None:
        several = len(self.board.agents) > 1
        self.query_one("#prompt", Static).update(f"{name_of(self.board, self.target())} > " if several else "> ")
        if self.menu_mode is None:
            self.query_one("#box", Input).placeholder = self.placeholder()

    def placeholder(self) -> str:
        """What the empty box invites to: a task, or a message to the agent that would get it."""
        if self.state != "working":
            return PLACEHOLDER
        if (question := self.blocking_question()) is not None:
            return f"Type your answer to {name_of(self.board, question.agent_id)}, or / for commands"
        if len(self.board.waiting()) > 1:
            return "Answer with /answer <id> <text>, or / for commands"
        return f"Message {name_of(self.board, self.target())}, or / for commands"

    def refresh_roster(self) -> None:
        """With several agents, one row over the box counts them by state, each count in the colour of its state."""
        roster = self.query_one("#roster", Static)
        views = list(self.board.agents.values())
        roster.display = len(views) > 1
        if not roster.display:
            return
        tokens = self.tokens
        line = Text(f"{len(views)} agents", style=tokens["ink-muted"], no_wrap=True)
        counts = {state: sum(view.state == state for view in views) for state in LIVE}
        ended = len(views) - sum(counts.values())
        for state, count in counts.items():
            if count:
                line.append("  ")
                line.append(badge(state, tokens, f"{count} {state}"))
        if ended:
            line.append(f"  {ended} ended", style=tokens["ink-muted"])
        self.roster = line.plain
        roster.update(line)

    def tick(self) -> None:
        """Once a second. A tick that falls due while the app is shutting down finds no screen to draw on."""
        if not self.is_running:
            return
        for agent_id in list(self.board.agents) if self.running() else []:
            if self.board.agents[agent_id].state in LIVE:
                self.measure(agent_id)
        try:
            self.pulse()
            self.current().tick()
            self.refresh_ask()
            self.refresh_status()
        except Exception as error:
            self.drawing_failed(error)

    def pulse(self) -> None:
        """Once a second, redraw only the rows of tool calls that are running (their age ticks), and learn the
        last line of output of each running command and whether a background job has ended."""
        by_agent: dict[str, list[Step]] = {}
        for step in self.board.running():
            by_agent.setdefault(step.agent, []).append(step)
        for agent_id, steps in by_agent.items():
            jobs = getattr(self.live_agent(agent_id), "jobs", None)
            shells = [step for step in steps if step.name == "sh"]
            if jobs is not None and shells:
                waiting = [job for job in jobs.list() if job.state == "running" and not job.background]
                for step, job in zip(shells, waiting):
                    self.board.progress(step, last_line(job.output_path))
        for step in self.board.running():
            self.board.tell("change", step)
        for step in self.board.jobbed():
            job = getattr(self.live_agent(step.agent), "jobs", None)
            found = job.get(step.job) if job is not None else None
            if found is not None and found.state != "running":
                self.board.settle_job(step, found.state)

    def refresh_status(self) -> None:
        """The state of the run, written after the tabs: what no longer fits is left out, never cut in half."""
        tokens, policy = self.tokens, self.loaded.policy
        muted = tokens["ink-muted"]
        items: dict[str, Text] = {}
        if title := self.title_of():
            items["name" if self.label else "title"] = Text(short(title, NAME_SHOWN), style=tokens["ink"])
        items["model"] = Text(self.model_of(self.focus_agent, effort=True), style=muted)
        if self.state == "working":
            items["state"] = Text.assemble(("working ", tokens["tide"]), (elapsed(self.elapsed()), muted))
            if calls := [s for s in self.board.running() if s.agent == self.focus_agent]:
                more = f" +{len(calls) - 1}" if len(calls) > 1 else ""
                items["state"].append(f"  {calls[0].name} {ticking(self.board.now() - calls[0].ts)}{more}", style=tokens["tide"])
        else:
            colour = {"idle": tokens["ink"], "replied": tokens["ink"], "delivered": tokens["moss"], "stopped": muted, "cancelled": muted, "budget": tokens["sun"]}.get(self.state, tokens["down"])
            items["state"] = Text("waiting for you" if self.state == "replied" else self.state, style=colour)
        if self.board.agents:
            cap = policy.budget.dollars
            spent = self.board.total
            warn = cap and spent >= 0.8 * cap
            items["cost"] = Text(money(spent) + (f" of {money(cap)}" if cap else ""), style=tokens["sun"] if warn else muted)
            view = self.board.agents.get(self.focus_agent)
            limit = self.compact_limit(self.focus_agent)
            if view is not None and limit:
                items["context"] = Text(f"context {number(view.context)}/{number(limit)}", style=muted)
            count = sum(v.calls for v in self.board.agents.values())
            items["steps"] = Text(f"{number(count)} step{'' if count == 1 else 's'}", style=muted)
            if waiting := len(self.board.waiting()):
                items["waiting"] = Text(f"◆ {waiting} waiting", style=tokens["clay"])
        if jobs := len(self.board.jobbed()):
            items["jobs"] = Text(f"{jobs} job{'s' if jobs > 1 else ''} running", style=tokens["sun"])
        if self.run_id:
            items["run"] = Text(f"session {self.run_id}", style=muted)
        rule = Text(" │ ", style=tokens["ink-faint"])
        room = self.size.width - PAGE_MARGIN - TABS_WIDTH - 2
        line = Text.assemble(("│ ", tokens["ink-faint"]), fitted(items, room, rule))
        line.no_wrap = True
        line.overflow = "ellipsis"
        self.query_one("#stats", Static).update(line)
        self.refresh_roster()


def run(cwd: Path, load: Load, factory: Callable[[], Provider] | None = None, task: str = "") -> int:
    SynthicApp(cwd, load, factory, task).run()
    return 0
