"""Click CLI for the ``instagraal-report`` command: the report of a run (CONVENTIONS.md § 12)."""

import pathlib

import click

from ..report import ReportError, write_report
from ..version import __version__ as VERSION_NUMBER


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(VERSION_NUMBER, "-V", "--version")
@click.argument(
    "output_dir",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    metavar="OUTPUT_DIR",
)
@click.option(
    "-p",
    "--prefix",
    default=None,
    help=(
        "The sample's name, which names the report's files: the run's --cool-name. By default, that of the run's "
        "log in OUTPUT_DIR, <sample>.instagraal_<YYYYMMDDHHMMSS>.log, the newest if there are several."
    ),
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Replace the sample's report, if OUTPUT_DIR has one.",
)
def main(output_dir: pathlib.Path, prefix: str | None, force: bool) -> None:
    """Write the report of an instagraal-endtoend run, from its output directory.

    \b
    It reads OUTPUT_DIR only, and writes there, named after the sample:
      <sample>.report.txt        every number of the report, for scripts
      <sample>.report_mqc.yaml   the run's row in MultiQC's General Statistics
      <sample>.report.html       the page: the run and its steps, the assembly
                                 before and after, refine's joins, the
                                 contact maps
    instagraal-endtoend runs it at its end.
    """
    try:
        paths = write_report(output_dir, prefix=prefix, force=force)
    except ReportError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo("The report of the run:")
    for path in paths:
        click.echo(f"  {path}")
