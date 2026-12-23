"""Main CLI implementation for vlmrun."""

from __future__ import annotations

import sys
from typing import Optional

import typer
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from vlmrun.cli._cli.artifacts import app as artifacts_app
from vlmrun.cli._cli.chat import CHAT_HELP, chat
from vlmrun.cli._cli.config import app as config_app, resolve_config
from vlmrun.cli._cli.execute import EXECUTE_HELP, execute
from vlmrun.cli._cli.executions import app as executions_app
from vlmrun.cli._cli.files import app as files_app
from vlmrun.cli._cli.gateway import app as gateway_app
from vlmrun.cli._cli.generate import GENERATE_HELP, generate
from vlmrun.cli._cli.hub import app as hub_app
from vlmrun.cli._cli.models import app as models_app
from vlmrun.cli._cli.predictions import app as predictions_app
from vlmrun.cli._cli.realtime import RT_HELP, rt
from vlmrun.cli._cli.skills import app as skills_app

app = typer.Typer(
    name="vlmrun",
    help="CLI for VLM Run (https://app.vlm.run)",
    add_completion=True,
    no_args_is_help=True,
)

console = Console()


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        from vlmrun import version

        rprint(f"vlmrun version: {version.__version__}")
        raise typer.Exit()


def check_credentials(api_key: Optional[str]) -> None:
    """Check if resolved API key is present and show helpful message if missing."""
    if not api_key:
        console.print("\n[red bold]Error:[/] API key not found! 🔑\n")
        console.print(
            Panel(
                Text.from_markup(
                    "To use the VLM Run CLI, you need to provide an API key. You can either:\n\n"
                    "1. Set it in your config:\n"
                    "   [green]vlmrun config set --api-key 'your-api-key'[/]\n\n"
                    "2. Set it as an environment variable:\n"
                    "   [green]export VLMRUN_API_KEY='your-api-key'[/]\n\n"
                    "3. Pass it directly as an argument:\n"
                    "   [green]vlmrun --api-key 'your-api-key' ...[/]\n\n"
                    "Get your API key at: [blue]https://app.vlm.run/dashboard[/]"
                ),
                title="API Key Required",
                border_style="red",
            )
        )
        raise typer.Exit(1)


def is_help_requested() -> bool:
    """Check if --help or -h is in the command line arguments."""
    return "--help" in sys.argv or "-h" in sys.argv


def is_gateway_subcommand(subcommand: str | None) -> bool:
    """Return True when the invoked subcommand runs on the gateway."""
    return subcommand in {"gw", "gateway", "rt"}


@app.callback()
def main(
    ctx: typer.Context,
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="VLMRUN_API_KEY",
        help="VLM Run API key. Can also be set via VLMRUN_API_KEY environment variable.",
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        envvar="VLMRUN_BASE_URL",
        help="VLM Run API base URL. Can also be set via VLMRUN_BASE_URL environment variable.",
    ),
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        help="Enable debug mode.",
    ),
) -> None:
    """VLM Run CLI tool for interacting with the VLM Run API platform."""
    if ctx.resilient_parsing or is_help_requested():
        return

    if ctx.invoked_subcommand is not None and ctx.invoked_subcommand != "config":
        from vlmrun.client import VLMRun

        cfg = resolve_config(api_key=api_key, base_url=base_url)
        gateway_command = is_gateway_subcommand(ctx.invoked_subcommand)
        if not gateway_command:
            check_credentials(cfg.api_key)
        ctx.obj = VLMRun(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            require_api_key=not gateway_command,
        )


# Add subcommands
app.command("chat", help=CHAT_HELP, context_settings={"max_content_width": 120})(chat)
app.command(
    "execute",
    help=EXECUTE_HELP,
    no_args_is_help=True,
    context_settings={"max_content_width": 120},
)(execute)
app.command(
    "generate",
    help=GENERATE_HELP,
    no_args_is_help=True,
    context_settings={"max_content_width": 120},
)(generate)
app.command("rt", help=RT_HELP, context_settings={"max_content_width": 120})(rt)
app.add_typer(executions_app, name="executions")
app.add_typer(predictions_app, name="predictions")
app.add_typer(files_app, name="files")
app.add_typer(hub_app, name="hub")
app.add_typer(gateway_app, name="gateway")
app.add_typer(gateway_app, name="gw")
app.add_typer(models_app, name="models")
app.add_typer(skills_app, name="skills")
app.add_typer(artifacts_app, name="artifacts")
app.add_typer(config_app, name="config")

if __name__ == "__main__":
    app()
