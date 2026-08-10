"""Built-in deterministic skills for ARISE.

The :class:`SkillRouter` intercepts user messages and handles the ones
it can answer exactly (calculator, time/date, memory, file search,
opening apps/sites, notes, system info, help).  When no skill matches,
``try_handle`` returns ``None`` and the caller falls through to the
neural chat brain.

Pure stdlib only -- this layer must work even before the neural core
is trained, so numpy is never imported here.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import webbrowser
from datetime import datetime
from pathlib import Path

from .memory import Memory


# ----------------------------------------------------------------------
# calculator: hand-written recursive-descent parser (no eval, ever)
# ----------------------------------------------------------------------
class _CalcError(ValueError):
    """Raised when an arithmetic expression cannot be evaluated."""


_NUM_RE = re.compile(r"\d+(?:\.\d+)?|\.\d+")


def _calc_tokens(expr: str) -> list[object]:
    """Tokenize *expr* into floats and single-character operators."""
    tokens: list[object] = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        match = _NUM_RE.match(expr, i)
        if match:
            tokens.append(float(match.group()))
            i = match.end()
            continue
        if ch in "+-*/^()":
            tokens.append(ch)
            i += 1
            continue
        raise _CalcError(f"unexpected character {ch!r}")
    return tokens


class _Calc:
    """Recursive-descent evaluator for + - * / ^ ( ) with unary minus.

    Grammar::

        expr  := term  (('+'|'-') term)*
        term  := unary (('*'|'/') unary)*
        unary := ('-'|'+') unary | power
        power := atom ('^' unary)?          (right-associative)
        atom  := NUMBER | '(' expr ')'
    """

    def __init__(self, tokens: list[object]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> object | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> object | None:
        token = self._peek()
        self.pos += 1
        return token

    def parse(self) -> float:
        """Evaluate the whole token stream or raise :class:`_CalcError`."""
        if not self.tokens:
            raise _CalcError("empty expression")
        value = self._expr()
        if self.pos != len(self.tokens):
            raise _CalcError("trailing input")
        return value

    def _expr(self) -> float:
        value = self._term()
        while self._peek() in ("+", "-"):
            op = self._next()
            rhs = self._term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _term(self) -> float:
        value = self._unary()
        while self._peek() in ("*", "/"):
            op = self._next()
            rhs = self._unary()
            if op == "*":
                value *= rhs
            else:
                if rhs == 0:
                    raise _CalcError("division by zero")
                value /= rhs
        return value

    def _unary(self) -> float:
        if self._peek() == "-":
            self._next()
            return -self._unary()
        if self._peek() == "+":
            self._next()
            return self._unary()
        return self._power()

    def _power(self) -> float:
        value = self._atom()
        if self._peek() == "^":
            self._next()
            exponent = self._unary()
            try:
                value = value ** exponent
            except (OverflowError, ZeroDivisionError) as exc:
                raise _CalcError(str(exc)) from exc
            if isinstance(value, complex):
                raise _CalcError("complex result")
        return value

    def _atom(self) -> float:
        token = self._next()
        if isinstance(token, float):
            return token
        if token == "(":
            value = self._expr()
            if self._next() != ")":
                raise _CalcError("missing ')'")
            return value
        raise _CalcError(f"unexpected token {token!r}")


def _fmt_number(value: float) -> str:
    """Format a result, trimming a trailing ``.0`` from whole numbers."""
    rounded = round(value, 10)
    if rounded == int(rounded) and abs(rounded) < 1e15:
        return str(int(rounded))
    return repr(rounded)


# ----------------------------------------------------------------------
# trigger regexes (forgiving, case-insensitive)
# ----------------------------------------------------------------------
_CALC_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:calc(?:ulate)?|compute|evaluate|what\s+is|what's|whats)\s+",
    re.I,
)
_PERCENT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", re.I
)
_EXPR_CHARS_RE = re.compile(r"[\d\s.,+\-*/^()]+")
_EXPR_FIND_RE = re.compile(r"[-+(]?\s*\d[\d\s.,+\-*/^()]*")
_OPERATOR_RE = re.compile(r"[+*/^]|[\d)]\s*-\s*[\d(.]")

_TIME_RE = re.compile(
    r"\b(?:what\s+time|time\s+is\s+it|current\s+(?:time|date)|tell\s+me\s+the\s+time"
    r"|what\s+day|what\s+date|what'?s\s+the\s+(?:time|date|day)|today'?s\s+date)\b",
    re.I,
)
_HELP_RE = re.compile(
    r"(?:please\s+)?(?:help|show\s+help|commands|capabilities"
    r"|what\s+(?:all\s+)?can\s+you\s+do|what\s+do\s+you\s+do)[\s?!.]*",
    re.I,
)
_REMEMBER_RE = re.compile(r"remember\s+(?:that\s+)?(.+)", re.I | re.S)
_RECALL_RE = re.compile(
    r"(?:recall|what\s+do\s+you\s+(?:know|remember)\s+about)\s+(.+)", re.I | re.S
)
_FIND_FILE_RE = re.compile(
    r"(?:find|search(?:\s+for)?|locate)\s+files?\s+"
    r"(?:named\s+|called\s+|for\s+|matching\s+)?(.+)",
    re.I,
)
_OPEN_RE = re.compile(r"open\s+(.+)", re.I)
_URL_PREFIX_RE = re.compile(r"^(?:https?://|www\.)", re.I)
_DOMAIN_RE = re.compile(r"^[\w-]+(?:\.[\w-]+)+(?:/\S*)?$")
_SYSINFO_RE = re.compile(r"\b(?:system\s+info(?:rmation)?|sysinfo|specs)\b", re.I)
_NOTE_ADD_RE = re.compile(r"(?:add\s+(?:a\s+)?note|note)\b[:,]?\s+(.+)", re.I | re.S)
_NOTE_SHOW_RE = re.compile(r"(?:show|list|view)\s+(?:my\s+)?notes?[\s?!.]*", re.I)
_NOTE_CLEAR_RE = re.compile(
    r"(?:clear|delete|remove|wipe)\s+(?:all\s+|my\s+)?notes?[\s?!.]*", re.I
)

_SKIP_DIRS = {"appdata", "node_modules", ".git", "__pycache__"}


class SkillRouter:
    """Routes a user message to the first deterministic skill that matches."""

    def __init__(self, memory: Memory, root: Path) -> None:
        """*memory* is the shared fact store; *root* is the project root
        (the folder containing ``data/`` and ``models/``)."""
        self.memory = memory
        self.root = Path(root)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def try_handle(self, text: str) -> str | None:
        """Return a finished reply if a skill matches, else ``None``.

        Anchored command-style skills are checked before the fuzzier
        time/calculator triggers so e.g. "note the time I woke up" is
        treated as a note, not a clock query.  A crash inside one skill
        never kills the chat loop -- it just falls through.
        """
        text = (text or "").strip()
        if not text:
            return None
        handlers = (
            self._try_help,
            self._try_notes,
            self._try_memory,
            self._try_file_search,
            self._try_open,
            self._try_system_info,
            self._try_time,
            self._try_calculator,
        )
        for handler in handlers:
            try:
                reply = handler(text)
            except Exception:
                reply = None
            if reply:
                return reply
        return None

    # ------------------------------------------------------------------
    # 1. calculator
    # ------------------------------------------------------------------
    def _try_calculator(self, text: str) -> str | None:
        """Handle '15% of 80', 'what is 23*(4+5)/3', '2^10', etc."""
        pm = _PERCENT_RE.search(text)
        if pm:
            part, whole = float(pm.group(1)), float(pm.group(2))
            result = part * whole / 100.0
            return (
                f"{_fmt_number(part)}% of {_fmt_number(whole)} "
                f"= {_fmt_number(result)}"
            )

        prefix = _CALC_PREFIX_RE.match(text)
        body = text[prefix.end():] if prefix else text
        body = body.strip().rstrip("?!=.").strip()
        if not body:
            return None

        if _EXPR_CHARS_RE.fullmatch(body):
            expr = body
        else:
            found = _EXPR_FIND_RE.search(body)
            if not found:
                return None
            expr = found.group().strip()

        expr = expr.replace(",", "").strip()
        if not re.search(r"\d", expr) or not _OPERATOR_RE.search(expr):
            return None

        try:
            value = _Calc(_calc_tokens(expr)).parse()
        except _CalcError as exc:
            if "zero" in str(exc):
                return "Hmm, that divides by zero -- there's no answer to that one."
            return None
        try:
            return f"{expr} = {_fmt_number(value)}"
        except (OverflowError, ValueError):
            return None  # inf / nan results are not worth reporting

    # ------------------------------------------------------------------
    # 2. time / date
    # ------------------------------------------------------------------
    def _try_time(self, text: str) -> str | None:
        """Friendly local time and/or date."""
        t = text.lower().strip().rstrip("?!. ").strip()
        if t not in ("time", "date", "day", "today") and not _TIME_RE.search(t):
            return None
        now = datetime.now()
        time_s = now.strftime("%I:%M %p").lstrip("0")
        date_s = f"{now.strftime('%A')}, {now.strftime('%B')} {now.day}, {now.year}"
        wants_time = bool(re.search(r"\btime\b", t))
        wants_date = bool(re.search(r"\b(?:date|day|today)\b", t))
        if wants_time and not wants_date:
            return f"It's {time_s} right now."
        if wants_date and not wants_time:
            return f"Today is {date_s}."
        return f"It's {time_s} on {date_s}."

    # ------------------------------------------------------------------
    # 3. memory (remember / recall)
    # ------------------------------------------------------------------
    def _try_memory(self, text: str) -> str | None:
        """'remember <fact>' stores; 'recall <topic>' searches."""
        m = _REMEMBER_RE.match(text)
        if m:
            fact = m.group(1).strip().rstrip(".")
            if not fact:
                return "Tell me what to remember, e.g. 'remember my exam is on Friday'."
            self.memory.add(fact)
            return f'Got it -- I\'ll remember: "{fact}"'

        m = _RECALL_RE.match(text)
        if m:
            topic = m.group(1).strip().rstrip("?!. ")
            if not topic:
                return None
            hits = self.memory.search(topic)
            if not hits:
                return (
                    f"I don't know anything about {topic} yet. "
                    "Teach me with 'remember <fact>'."
                )
            bullets = "\n".join(f"- {hit}" for hit in hits)
            return f"Here's what I know about {topic}:\n{bullets}"
        return None

    # ------------------------------------------------------------------
    # 4. file search
    # ------------------------------------------------------------------
    def _try_file_search(self, text: str) -> str | None:
        """'find file <pattern>' walks the home folder for matching names."""
        m = _FIND_FILE_RE.match(text)
        if not m:
            return None
        pattern = m.group(1).strip().strip("'\"").rstrip("?!. ")
        if not pattern:
            return None

        home = Path.home()
        needle = pattern.lower()
        results: list[str] = []
        visited = 0
        for dirpath, dirnames, filenames in os.walk(home):
            visited += 1
            if visited > 30000:
                break
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d.lower() not in _SKIP_DIRS
            ]
            for name in filenames:
                if needle in name.lower():
                    results.append(os.path.join(dirpath, name))
                    if len(results) >= 15:
                        break
            if len(results) >= 15:
                break

        if not results:
            return f"No files matching '{pattern}' found under {home}."
        header = f"Found {len(results)} file(s) matching '{pattern}':"
        if len(results) >= 15:
            header = f"Found 15+ files matching '{pattern}' (showing the first 15):"
        return header + "\n" + "\n".join(results)

    # ------------------------------------------------------------------
    # 5. open (URLs, apps, files, folders)
    # ------------------------------------------------------------------
    def _try_open(self, text: str) -> str | None:
        """'open <thing>': URLs go to the browser, the rest to the shell."""
        m = _OPEN_RE.match(text)
        if not m:
            return None
        target = m.group(1).strip().strip("'\"").rstrip("?!. ")
        if not target:
            return None

        # 1) explicit URLs
        if _URL_PREFIX_RE.match(target):
            url = target if target.lower().startswith("http") else f"https://{target}"
            webbrowser.open(url)
            return f"Opening {url} in your browser."

        # 2) existing files / folders (also try relative to home)
        expanded = os.path.expandvars(os.path.expanduser(target))
        for candidate in (Path(expanded), Path.home() / expanded):
            if candidate.exists():
                try:
                    os.startfile(str(candidate))  # type: ignore[attr-defined]
                    return f"Opening {candidate}."
                except OSError:
                    break

        # 3) bare domains like 'github.com'
        if "." in target and " " not in target and _DOMAIN_RE.match(target):
            url = f"https://{target}"
            webbrowser.open(url)
            return f"Opening {url} in your browser."

        # 4) app names: let the Windows shell resolve them (notepad, calc, ...)
        for candidate in (target, f"{target}.exe"):
            try:
                os.startfile(candidate)  # type: ignore[attr-defined]
                return f"Opening {target}."
            except OSError:
                continue
        return (
            f"I couldn't open '{target}' -- it doesn't seem to be an app, "
            "file, or site I can reach from here. Maybe try the full path?"
        )

    # ------------------------------------------------------------------
    # 6. notes
    # ------------------------------------------------------------------
    def _notes_path(self) -> Path:
        return self.root / "data" / "notes.json"

    def _load_notes(self) -> list[str]:
        """Read notes.json, tolerating missing/corrupt files."""
        try:
            data = json.loads(
                self._notes_path().read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        notes: list[str] = []
        for entry in data:
            if isinstance(entry, str):
                notes.append(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("text"), str):
                notes.append(entry["text"])
        return notes

    def _save_notes(self, notes: list[str]) -> None:
        path = self._notes_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _try_notes(self, text: str) -> str | None:
        """'note <text>' adds, 'show notes' lists, 'clear notes' empties."""
        t = text.lower().strip()
        if _NOTE_SHOW_RE.fullmatch(t) or t in ("notes", "my notes"):
            notes = self._load_notes()
            if not notes:
                return "You don't have any notes yet. Add one with 'note <text>'."
            listing = "\n".join(f"{i}. {note}" for i, note in enumerate(notes, 1))
            return f"Your notes:\n{listing}"

        if _NOTE_CLEAR_RE.fullmatch(t):
            self._save_notes([])
            return "All notes cleared."

        m = _NOTE_ADD_RE.match(text)
        if m:
            note = m.group(1).strip()
            if not note:
                return None
            notes = self._load_notes()
            notes.append(note)
            self._save_notes(notes)
            return f"Note #{len(notes)} saved."
        return None

    # ------------------------------------------------------------------
    # 7. system info
    # ------------------------------------------------------------------
    def _try_system_info(self, text: str) -> str | None:
        """Platform, CPU, disk, and Python details."""
        if not _SYSINFO_RE.search(text):
            return None
        drive = Path.home().anchor or str(Path.home())
        gb = 1024 ** 3
        try:
            total, _used, free = shutil.disk_usage(drive)
            disk_line = f"- Disk ({drive}): {free / gb:.1f} GB free of {total / gb:.1f} GB"
        except OSError:
            disk_line = f"- Disk ({drive}): unavailable"
        return "\n".join(
            [
                "System information:",
                f"- OS: {platform.platform()}",
                f"- Machine: {platform.machine()}",
                f"- Processor: {platform.processor() or 'unknown'}",
                f"- CPU cores: {os.cpu_count()}",
                disk_line,
                f"- Python: {platform.python_version()}",
            ]
        )

    # ------------------------------------------------------------------
    # 8. help
    # ------------------------------------------------------------------
    def _try_help(self, text: str) -> str | None:
        """Short capability list."""
        if not _HELP_RE.fullmatch(text.strip()):
            return None
        return (
            "Here's what I can do:\n"
            "- Math: 'what is 23*(4+5)/3', '2^10', '15% of 80'\n"
            "- Time & date: 'what time is it', 'date'\n"
            "- Memory: 'remember <fact>', 'what do you know about <topic>'\n"
            "- Find files: 'find file <name>'\n"
            "- Open things: 'open notepad', 'open github.com'\n"
            "- Notes: 'note <text>', 'show notes', 'clear notes'\n"
            "- System info: 'specs'\n"
            "Anything else goes to my neural chat brain -- a tiny GPT trained "
            "right on this PC. Type /learn to make me retrain on our chats."
        )
