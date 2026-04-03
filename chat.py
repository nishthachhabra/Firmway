"""
chat.py – interactive CLI chat loop for the Firmway RAG system.

Usage:
    python chat.py [--debug]
"""

import argparse
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# ── optional rich formatting ─────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.text import Text
    _console = Console()
    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


def _print(msg: str, style: str = "") -> None:
    if _HAS_RICH:
        _console.print(msg, style=style)
    else:
        print(msg)


def _print_answer(answer: str) -> None:
    if _HAS_RICH:
        _console.print(Markdown(answer))
    else:
        print(answer)


def _print_sources(companies: list[dict]) -> None:
    if not companies:
        return
    if _HAS_RICH:
        lines = []
        for c in companies:
            sim = c.get("similarity", 0)
            lines.append(
                f"  [bold]{c['name']}[/bold]  ({c['industry']}, {c['location']})  "
                f"[dim]score={sim:.3f}[/dim]"
            )
        _console.print(Panel("\n".join(lines), title="[dim]Retrieved records[/dim]", expand=False))
    else:
        print("\n── Retrieved records ──")
        for c in companies:
            sim = c.get("similarity", 0)
            print(f"  {c['name']} ({c['industry']}, {c['location']})  score={sim:.3f}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Firmway RAG CLI")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="Hide the list of retrieved company records",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.WARNING,
        format="%(levelname)s  %(name)s  %(message)s",
    )

    # Validate config ─────────────────────────────────────────────────────────
    missing = [k for k in ("ANTHROPIC_API_KEY", "DATABASE_URL") if not os.getenv(k)]
    if missing:
        _print(
            f"[red]Error:[/red] missing environment variables: {', '.join(missing)}\n"
            "Copy .env.example to .env and fill in your credentials."
            if _HAS_RICH else
            f"Error: missing environment variables: {', '.join(missing)}",
            style="bold red" if not _HAS_RICH else "",
        )
        sys.exit(1)

    # Lazy import so env is loaded first
    from rag import ask

    _print("\n[bold cyan]Firmway Company Intelligence[/bold cyan]" if _HAS_RICH else "\nFirmway Company Intelligence")
    _print("Ask anything about the German manufacturing companies database.")
    _print('Type [italic]exit[/italic] or [italic]quit[/italic] to stop.\n' if _HAS_RICH else "Type 'exit' to stop.\n")

    while True:
        try:
            if _HAS_RICH:
                question = _console.input("[bold green]>[/bold green] ").strip()
            else:
                question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            _print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            _print("Bye!")
            break

        try:
            answer, companies = ask(question)
        except Exception as exc:
            _print(f"[red]Error:[/red] {exc}" if _HAS_RICH else f"Error: {exc}")
            if args.debug:
                import traceback
                traceback.print_exc()
            continue

        _print_answer(answer)
        if not args.no_sources:
            _print_sources(companies)


if __name__ == "__main__":
    main()
