"""ARISE command-line interface.

A small interactive REPL wrapped around :class:`arise.assistant.Assistant`.
Run it with ``python -m arise`` (or ``run.bat``) from the project root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .assistant import Assistant

_VIOLET = "\x1b[95m"
_DIM = "\x1b[35m"
_RESET = "\x1b[0m"

_BANNER = r"""
    _    ____  ___ ____  _____
   / \  |  _ \|_ _/ ___|| ____|
  / _ \ | |_) || |\___ \|  _|
 / ___ \|  _ < | | ___) | |___
/_/   \_\_| \_\___|____/|_____|
""".strip("\n")

_TAGLINE = "your own AI — fully local, built from scratch"

_HELP = """\
Commands:
  /status   show the assistant status (neural core, training step, memory)
  /learn    fold recent conversations back into the training data
  /facts    list the facts ARISE remembers about you
  /help     show this help
  /exit     leave (also /quit, Ctrl+C)

What I can do:
  - chat freely (the neural core answers once it has been trained)
  - arithmetic: just type an expression like 2*(3+4)/5
  - memory: tell me to remember something and ask about it later
  - notes: add and list quick notes
  - time and date, greetings, and other built-in skills
"""


def _use_color() -> bool:
    """Return True when stdout is an interactive terminal."""
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(isatty and isatty())


def _color(text: str, code: str) -> str:
    """Wrap ``text`` in an ANSI color when stdout is a real terminal."""
    if _use_color():
        return code + text + _RESET
    return text


def _fact_lines(assistant: Assistant) -> list[str]:
    """Best-effort listing of stored facts from the assistant's memory."""
    memory = getattr(assistant, "memory", None)
    if memory is None:
        return []

    # Preferred path: the Memory API exposes facts via .all().
    all_fn = getattr(memory, "all", None)
    if callable(all_fn):
        try:
            return [f"  - {item}" for item in all_fn()]
        except Exception:
            pass

    facts: object = None
    if isinstance(memory, dict):
        facts = memory.get("facts", memory)
    else:
        for name in ("facts", "data", "store", "entries"):
            value = getattr(memory, name, None)
            if value is not None and not callable(value):
                facts = value
                break

    if isinstance(facts, dict):
        return [f"  - {key}: {value}" for key, value in facts.items()]
    if isinstance(facts, (list, tuple)):
        return [f"  - {item}" for item in facts]
    return []


def main() -> None:
    """Run the interactive ARISE REPL."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    if os.name == "nt" and _use_color():
        os.system("")  # nudge the classic Windows console into ANSI mode

    root = Path(__file__).resolve().parents[1]
    assistant = Assistant(root)

    print(_color(_BANNER, _VIOLET))
    print(_color(_TAGLINE, _DIM))
    print(assistant.status())
    print("commands: /status  /learn  /facts  /help  /exit")
    print()

    try:
        while True:
            text = input("You > ").strip()
            if not text:
                continue
            command = text.lower()
            if command in ("/exit", "/quit"):
                print("ARISE > goodbye, hunter.")
                break
            if command == "/status":
                print(assistant.status())
            elif command == "/learn":
                print(assistant.learn())
            elif command == "/facts":
                lines = _fact_lines(assistant)
                if lines:
                    print("Facts I remember:")
                    print("\n".join(lines))
                else:
                    print("No facts stored yet — try telling me to remember something.")
            elif command == "/help":
                print(_HELP)
            else:
                print("ARISE > " + assistant.respond(text))
    except (KeyboardInterrupt, EOFError):
        print("\nARISE > goodbye, hunter.")


if __name__ == "__main__":
    main()
