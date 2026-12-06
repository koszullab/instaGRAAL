"""The report of an ``instagraal-endtoend`` run, for one sample (CONVENTIONS.md § 12).

``instagraal-report`` reads what a run left in its output directory, and
nothing else, and writes the report there, in three files named after the
sample: ``<sample>.report.txt``, every number of the report, for scripts;
``<sample>.report_mqc.yaml``, the sample's row of MultiQC's General
Statistics; and ``<sample>.report.html``, a page to read the run with.
chromokit's report kit, :mod:`instagraal._report`, writes them, as it writes
metaTOR's and hicstuff's. ``instagraal-endtoend`` runs it at its end.

:func:`collect` gathers the run into a report: the run, as its log's header
records it, and the steps it ran; the assembly before and after, with
``instagraal-stats``' numbers; refine's joins and circular scaffolds; and the
contacts within a sequence, before and after. :func:`write_report` writes it.
``docs/formats.md`` documents every key of ``report.txt``.
"""

import dataclasses
import datetime
import itertools
import os
import pathlib
import re
import shlex
from typing import TYPE_CHECKING

from . import _report as kit
from ._scaffold_io import _parse_fasta, parse_info_frags
from .assembly_stats import length_stats
from .log import read_log_header
from .version import __version__

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "FORMAT_VERSION",
    "TOOL",
    "ReportError",
    "Run",
    "Step",
    "collect",
    "find_log",
    "read_run_log",
    "write_report",
]

#: The version of the format of report.txt and report_mqc.yaml: a key, a
#: column, a unit or a MultiQC id that changes or goes raises it; one that
#: comes does not.
FORMAT_VERSION = 1

#: MultiQC's General Statistics columns: the N50 before and after, and the
#: scaffolds. They are also the first cards of the page's overview.
COLUMNS = (
    (
        "contig_n50_bp",
        "contigs",
        {"title": "Contig N50", "description": "N50 of the contigs, before scaffolding", "suffix": " bp", "format": "{:,.0f}"},
    ),
    (
        "scaffold_n50_bp",
        "scaffolds",
        {"title": "Scaffold N50", "description": "N50 of the scaffolds, after", "suffix": " bp", "format": "{:,.0f}"},
    ),
    (
        "scaffolds",
        "scaffolds",
        {"title": "Scaffolds", "description": "Sequences of the final assembly", "format": "{:,.0f}"},
    ),
)

#: instaGRAAL, as its reports name it.
TOOL = kit.Tool(
    name="instaGRAAL",
    version=__version__,
    format_version=FORMAT_VERSION,
    columns=COLUMNS,
    id="instagraal",
    description="instaGRAAL runs: the N50 of the assembly before and after scaffolding, and its scaffolds",
    docs="https://koszullab.github.io/instaGRAAL/formats/#the-report-of-a-run",
    template=pathlib.Path(__file__).resolve().parent / "templates" / "report.html.j2",
)

#: The most rows of a table that the page shows: report.txt has them all.
PAGE_ROWS = 1000
#: The most scaffolds that the plot of their lengths shows: the longest.
PLOT_SCAFFOLDS = 100

#: The final assembly and its layout, as instagraal-endtoend names them.
FINAL_GENOME_NAME = "final_genome.fa"
FINAL_INFO_FRAGS_NAME = "final_info_frags.txt"

#: The log of a run (instagraal.log.log_file_name):
#: <sample>.instagraal_<YYYYMMDDHHMMSS>.log, or instagraal_<…>.log.
LOG_NAME = re.compile(r"(?:(?P<sample>.+)\.)?instagraal_(?P<stamp>\d{14})\.log")
#: A record of a log, after its header: <date> :: <level> :: <message>.
_RECORD = re.compile(r"\d{4}-\d\d-\d\d,\d\d:\d\d:\d\d :: [A-Z]+ :: (?P<message>.*)")
#: The lines of instagraal-endtoend that the report reads: a step's command
#: line, as it prints it before running the step, and the step's end.
_STEP_COMMAND = re.compile(r"  \$ (?P<command>.+)")
_STEP_DONE = re.compile(r"  Done\. \((?P<seconds>\d+(?:\.\d+)?)s\)")
#: The step that each program runs, as instagraal-endtoend names its steps.
STEP_NAMES = {
    "instagraal-pre": "pre",
    "instagraal": "mcmc",
    "instagraal-polish": "polish",
    "instagraal-refine": "refine",
    "instagraal-post": "post",
    "instagraal-stats": "stats",
}
#: The pixels of a cool file that are read at a time.
_PIXEL_CHUNK = 5_000_000

#: The lines of refine_report.txt that the report reads.
_REFINE_NO_LAYOUT = re.compile(r"Input layout: none given")
_REFINE_SECOND_PASS = re.compile(r"  second pass over whole scaffolds .*: (?P<what>not run|\d+ joins)")
_REFINE_SHORT = re.compile(
    r"  contigs < [\d,]+ bp: (?:(?P<placed>\d+) of (?P<short>\d+) \(|(?P<alone>\d+) \()",
)
_REFINE_RECENTERED = re.compile(r"  (?P<scaffold>\S+): [\d,]+ bp, closure score .*; recentered on its GC skew")


class ReportError(Exception):
    """An output directory that instagraal-report cannot report on, and why."""


@dataclasses.dataclass
class Step:
    """A step of a run: its name, its program and command line, and how long it took (None if it did not end)."""

    step: str
    program: str
    command: str
    seconds: float | None = None


@dataclasses.dataclass
class Run:
    """A run's report, and what its page shows besides: its plots, the files it links to, and its inputs."""

    report: kit.Report
    figures: dict
    links: dict
    inputs: dict

    @property
    def sample(self) -> str:
        return self.report.sample


# ---------------------------------------------------------------------------
# The run's log
# ---------------------------------------------------------------------------


def find_log(output_dir: str | os.PathLike, prefix: str | None = None) -> pathlib.Path | None:
    """The log of the run in *output_dir*: the newest ``<sample>.instagraal_<YYYYMMDDHHMMSS>.log``.

    With *prefix*, the newest log of that sample. None if there is none.
    """
    found = []
    for path in pathlib.Path(output_dir).iterdir():
        match = LOG_NAME.fullmatch(path.name)
        if match and path.is_file() and (prefix is None or match["sample"] == prefix):
            found.append((match["stamp"], path.name, path))
    return max(found)[2] if found else None


def read_run_log(path: str | os.PathLike) -> tuple[dict[str, str], list[Step]]:
    """The header of a run's log, and the steps that the run ran, in order.

    A step is a command line that instagraal-endtoend printed (``  $ …``)
    before running it, and its end (``  Done. (12.3s)``), which gives how long
    it took. The report's own step is left out.
    """
    header = read_log_header(pathlib.Path(path))
    steps: list[Step] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.rstrip("\n") == "---":
                break
        for line in handle:
            record = _RECORD.fullmatch(line.rstrip("\n"))
            if record is None:
                continue
            message = record["message"]
            command = _STEP_COMMAND.fullmatch(message)
            if command:
                try:
                    program = pathlib.PurePath(shlex.split(command["command"])[0]).name
                except (ValueError, IndexError):
                    continue
                steps.append(Step(STEP_NAMES.get(program, program), program, command["command"]))
                continue
            done = _STEP_DONE.fullmatch(message)
            if done and steps and steps[-1].seconds is None:
                steps[-1].seconds = float(done["seconds"])
    return header, [step for step in steps if step.program != "instagraal-report"]


def _header_value(text: str) -> object:
    """A value of the log's header, as report.txt writes it: None is NA, True and False are true and false."""
    return {"None": None, "True": True, "False": False}.get(text, text)


def _run_section(header: dict[str, str]) -> dict:
    """The run, from its log's header: the version that ran it, when it started, then its options."""
    version = re.fullmatch(r"v(\S+) log file", header.get("instagraal", ""))
    try:
        started = datetime.datetime.strptime(header.get("date", ""), "%Y-%m-%d %H:%M:%S").isoformat()
    except ValueError:
        started = None
    run = {"version": version[1] if version else None, "started": started}
    for key, value in header.items():
        if key not in ("instagraal", "date", "cmd") and key not in run and key == "".join(key.split()):
            run[key] = _header_value(value)
    return run


# ---------------------------------------------------------------------------
# The assembly before and after
# ---------------------------------------------------------------------------


def _assembly_section(one: str, many: str, lengths: list[int], gc_fraction: float | None) -> dict:
    """An assembly's statistics, as instagraal-stats computes them, under keys named after its sequences."""
    stats = length_stats(lengths, gc_fraction or 0.0)
    return {
        many: stats["n_contigs"],
        f"{many}_bp": stats["total_length"],
        f"{one}_n50_bp": stats["n50"],
        f"{one}_l50": stats["l50"],
        f"{one}_n90_bp": stats["n90"],
        f"{one}_l90": stats["l90"],
        f"{one}_max_bp": stats["largest_contig"],
        f"{one}_min_bp": stats["shortest_contig"],
        f"{one}_mean_bp": round(stats["mean_length"], 1),
        f"{one}_median_bp": stats["median_length"],
        "gc_pct": None if gc_fraction is None else gc_fraction * 100,
    }


def _contigs(pre_dir: pathlib.Path) -> tuple[list[int], float | None]:
    """The lengths of the contigs that instagraal-pre read (info_contigs.txt), and their G+C content
    (fragments_list.txt: its fragments cover the contigs)."""
    import pandas as pd

    contigs = pd.read_csv(pre_dir / "info_contigs.txt", sep="\t", usecols=["contig", "length"])
    gc_fraction = None
    fragments_list = pre_dir / "fragments_list.txt"
    if fragments_list.exists():
        fragments = pd.read_csv(fragments_list, sep="\t", usecols=lambda column: column in ("size", "gc_content"))
        bases = int(fragments["size"].sum()) if "size" in fragments else 0
        if bases and "gc_content" in fragments:
            gc_fraction = float((fragments["gc_content"] * fragments["size"]).round().sum()) / bases
    return [int(length) for length in contigs["length"]], gc_fraction


def _scaffolds(output_dir: pathlib.Path) -> tuple[list[tuple[str, int, int]], dict[str, list]]:
    """The scaffolds of the final assembly, in its order (name, length, G+C bases), and its layout."""
    scaffolds = []
    for record in _parse_fasta(output_dir / FINAL_GENOME_NAME):
        sequence = str(record.seq).upper()
        scaffolds.append((record.id, len(sequence), sequence.count("G") + sequence.count("C")))
    return scaffolds, parse_info_frags(str(output_dir / FINAL_INFO_FRAGS_NAME))


def _joins(pieces: list) -> int:
    """The joins of a scaffold of a layout: two pieces in a row from two contigs, where polish and refine
    write a junction."""
    return sum(1 for a, b in itertools.pairwise(pieces) if a[0] != b[0])


# ---------------------------------------------------------------------------
# instagraal-refine
# ---------------------------------------------------------------------------


def _refine(refine_dir: pathlib.Path) -> tuple[dict, "pd.DataFrame"]:
    """refine's joins and circular scaffolds, from junctions.tsv and refine_report.txt."""
    import pandas as pd

    joins = pd.read_csv(refine_dir / "junctions.tsv", sep="\t", dtype={"status": str}, keep_default_na=False)
    joins["status"] = joins["status"].where(joins["status"] != "", None)
    refined = joins[joins["layout"] == "refined"]["status"].value_counts()
    inputs = joins[joins["layout"] == "input"]
    layout = inputs["status"].value_counts()
    report_lines = []
    report_path = refine_dir / "refine_report.txt"
    if report_path.exists():
        report_lines = report_path.read_text(encoding="utf-8", errors="replace").splitlines()

    section: dict = {}
    # refine_report.txt says "Input layout: none given" when refine had none
    has_layout = not any(_REFINE_NO_LAYOUT.match(line) for line in report_lines) if report_lines else not inputs.empty
    layout_joins = len(inputs) if has_layout else None
    section["layout_joins"] = layout_joins
    for status in ("kept", "contradicted", "unsupported", "unresolved"):
        section[f"layout_{status}"] = int(layout.get(status, 0)) if has_layout else None
    kept = section["layout_kept"]
    section["layout_kept_fraction"] = kept / layout_joins if layout_joins else None
    section["joins"] = int(refined.get("joined", 0))
    second_pass = next((m["what"] for m in map(_REFINE_SECOND_PASS.match, report_lines) if m), None)
    section["second_pass"] = None if second_pass is None else second_pass != "not run"
    section["second_pass_joins"] = int(refined.get("extended", 0))
    short = next((m for m in map(_REFINE_SHORT.match, report_lines) if m), None)
    if short is None:
        section["short_contigs"], section["short_contigs_placed"] = (0, 0) if report_lines else (None, None)
    elif short["alone"] is not None:
        section["short_contigs"], section["short_contigs_placed"] = int(short["alone"]), 0
    else:
        section["short_contigs"], section["short_contigs_placed"] = int(short["short"]), int(short["placed"])
    section["circular_scaffolds"] = int(refined.get("closure", 0))
    section["recentered_scaffolds"] = sum(1 for line in report_lines if _REFINE_RECENTERED.match(line))
    return section, joins


# ---------------------------------------------------------------------------
# The contacts
# ---------------------------------------------------------------------------


def _cool_contacts(path: pathlib.Path) -> tuple[int, int]:
    """The contacts of a cool file, and those within a bin: within a contig, or a scaffold, when its bins
    are the contigs, or the scaffolds."""
    import cooler

    clr = cooler.Cooler(str(path))
    total = within = 0
    for start in range(0, int(clr.info["nnz"]), _PIXEL_CHUNK):
        pixels = clr.pixels()[start : start + _PIXEL_CHUNK]
        counts = pixels["count"]
        total += int(counts.sum())
        within += int(counts[pixels["bin1_id"] == pixels["bin2_id"]].sum())
    return total, within


def _contacts(post_dir: pathlib.Path, sample: str) -> dict | None:
    """The contacts, and the share within a contig before and within a scaffold after, from the cool files
    of instagraal-post. None without them."""
    contigs_cool, scaffolds_cool = post_dir / f"{sample}_contigs.cool", post_dir / f"{sample}_scaffolds.cool"
    if not contigs_cool.exists() and not scaffolds_cool.exists():
        return None
    section: dict = {"contacts": None, "intra_contig_fraction": None, "intra_scaffold_fraction": None}
    if scaffolds_cool.exists():
        total, within = _cool_contacts(scaffolds_cool)
        section["contacts"] = total
        section["intra_scaffold_fraction"] = within / total if total else None
    if contigs_cool.exists():  # instagraal-post writes it when the pairs have #chromsize lines
        total, within = _cool_contacts(contigs_cool)
        section["contacts"] = total
        section["intra_contig_fraction"] = within / total if total else None
    return section


# ---------------------------------------------------------------------------
# The page's plots and links
# ---------------------------------------------------------------------------


def _nx(lengths: list[int]) -> list[int]:
    """The Nx of an assembly for x from 0 to 100 % by 0.1 %: the length of the sequence that reaches x % of
    the assembly, the sequences taken from the longest."""
    ordered = sorted((length for length in lengths if length > 0), reverse=True)
    if not ordered:
        return []
    total, cumulative, index, curve = sum(ordered), ordered[0], 0, []
    for tenth in range(1001):
        while cumulative < total * tenth / 1000 and index < len(ordered) - 1:
            index += 1
            cumulative += ordered[index]
        curve.append(ordered[index])
    return curve


def _figures(contig_lengths: list[int], scaffolds: list[tuple[str, int, int]], contigs_of: dict[str, int]) -> dict:
    """The page's plots: the Nx curves before and after, and the lengths of the longest scaffolds."""
    x = [tenth / 10 for tenth in range(1001)]
    curves = [
        ("Contigs, before", _nx(contig_lengths), "dot"),
        ("Scaffolds, after", _nx([length for _name, length, _gc in scaffolds]), "solid"),
    ]
    nx = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": name,
                "x": x,
                "y": y,
                "line": {"shape": "hv", "dash": dash, "width": 2},
                "hovertemplate": f"N%{{x:.1f}}: %{{y:,}} bp<extra>{name}</extra>",
            }
            for name, y, dash in curves
        ],
        "layout": {
            "height": 340,
            "margin": {"l": 70, "r": 20, "t": 10, "b": 50},
            "xaxis": {"title": {"text": "x (% of the assembly)"}, "range": [0, 100]},
            "yaxis": {"title": {"text": "Nx (bp)"}, "type": "log", "dtick": 1},
            "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        },
    }
    longest = sorted(scaffolds, key=lambda scaffold: -scaffold[1])[:PLOT_SCAFFOLDS]
    lengths = {
        "data": [
            {
                "type": "bar",
                "x": [name for name, _length, _gc in longest],
                "y": [length for _name, length, _gc in longest],
                "customdata": [contigs_of.get(name) for name, _length, _gc in longest],
                "hovertemplate": "%{x}: %{y:,} bp, %{customdata} contigs<extra></extra>",
            }
        ],
        "layout": {
            "height": 340,
            "margin": {"l": 70, "r": 20, "t": 10, "b": 50},
            "xaxis": {"title": {"text": "Scaffolds, longest first"}, "showticklabels": False, "type": "category"},
            "yaxis": {"title": {"text": "Length (bp)"}},
        },
    }
    return {"plot-nx": nx, "plot-scaffolds": lengths}


def _relative(path: pathlib.Path, output_dir: pathlib.Path) -> str | None:
    """A file of the run as the page links to it, from the output directory; None if it is not there."""
    return path.relative_to(output_dir).as_posix() if path.is_file() else None


def _links(output_dir: pathlib.Path, sample: str, log: pathlib.Path | None, refined: bool) -> dict:
    """The run's outputs that the page links to (files), and the pictures it shows (maps)."""
    pre, post = output_dir / "pre", output_dir / "post"
    outputs = [
        output_dir / FINAL_GENOME_NAME,
        output_dir / FINAL_INFO_FRAGS_NAME,
        *([log] if log else []),
        post / f"{sample}_scaffolds_binned.mcool",
        post / f"{sample}_scaffolds.cool",
        post / f"{sample}_contigs.cool",
        post / f"{sample}_lifted.pairs.gz",
        *([output_dir / "refined" / "junctions.tsv", output_dir / "refined" / "refine_report.txt"] if refined else []),
        pre / f"{sample}.cool",
    ]
    files = [link for link in (_relative(path, output_dir) for path in outputs) if link]
    txt, _html, mqc = kit.report_files(sample)
    binned = sorted(post.glob(f"{sample}_scaffolds_binned_*.png"), key=lambda path: (len(path.name), path.name))
    maps = {
        "before": _relative(pre / f"{sample}_hic_map.png", output_dir),
        "after": _relative(binned[0], output_dir) if binned else None,
        "ps": _relative(post / f"{sample}_ps_curves.png", output_dir),
    }
    return {"files": [*files, txt, mqc], "maps": maps}


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _locate(output_dir: str | os.PathLike, prefix: str | None) -> tuple[pathlib.Path, pathlib.Path | None, str]:
    """The run's output directory, its log, and the sample's name: *prefix*, else the name of the log, else
    that of instagraal-pre's contact map. Raises :class:`ReportError` when the directory is not a run's."""
    output_dir = pathlib.Path(output_dir)
    if not output_dir.is_dir():
        raise ReportError(f"{output_dir}: no such directory")
    log = find_log(output_dir, prefix)
    match = LOG_NAME.fullmatch(log.name) if log else None
    cools = sorted((output_dir / "pre").glob("*.cool"))
    if prefix:
        if log is None and not (output_dir / "pre" / f"{prefix}.cool").is_file():
            raise ReportError(
                f"{output_dir}: no run of {prefix}: no {prefix}.instagraal_<YYYYMMDDHHMMSS>.log, no pre/{prefix}.cool"
            )
        sample = prefix
    elif match and match["sample"]:
        sample = match["sample"]
    elif len(cools) == 1:
        sample = cools[0].stem
    else:
        raise ReportError(f"{output_dir}: no log of a run names its sample (<sample>.instagraal_<date>.log); give --prefix")
    needed = [output_dir / FINAL_GENOME_NAME, output_dir / FINAL_INFO_FRAGS_NAME, output_dir / "pre" / "info_contigs.txt"]
    missing = [path.relative_to(output_dir).as_posix() for path in needed if not path.is_file()]
    if missing:
        raise ReportError(
            f"{output_dir} is not the output directory of a run of instagraal-endtoend that ended: no {', '.join(missing)}"
        )
    return output_dir, log, sample


def collect(output_dir: str | os.PathLike, prefix: str | None = None) -> Run:
    """Gather the run in *output_dir* into its report.

    Reads the run's log (the newest of the sample, *prefix*, if given), the
    contigs of ``pre/``, the final assembly and its layout, refine's
    ``junctions.tsv`` and ``refine_report.txt`` if the run refined, and the
    cool files of ``post/``. Raises :class:`ReportError` when the directory
    lacks the final assembly or the contigs.
    """
    output_dir, log, sample = _locate(output_dir, prefix)
    header, steps = read_run_log(log) if log else ({}, [])
    ran = {step.step for step in steps}
    # without a log, refined/ says whether the run refined; with one, its steps do,
    # since an earlier run in the same directory may have left refined/
    refined = (output_dir / "refined" / "junctions.tsv").is_file() and (("refine" in ran) if log else True)

    contig_lengths, contig_gc = _contigs(output_dir / "pre")
    scaffolds, layout = _scaffolds(output_dir)
    contigs_of = {name: len({piece[0] for piece in pieces}) for name, pieces in layout.items()}

    sections: dict = {
        "report": kit.report_section(TOOL, sample, {"output_dir": str(output_dir), "log": log.name if log else None}),
    }
    if log:
        sections["run"] = _run_section(header)
        sections["commands"] = {"endtoend": header.get("cmd")} | {step.step: step.command for step in steps}
    sections["contigs"] = _assembly_section("contig", "contigs", contig_lengths, contig_gc)
    gc_bases = sum(gc for _name, _length, gc in scaffolds)
    bases = sum(length for _name, length, _gc in scaffolds)
    sections["scaffolds"] = _assembly_section(
        "scaffold", "scaffolds", [length for _name, length, _gc in scaffolds], gc_bases / bases if bases else None
    )
    sections["scaffolds"]["joins"] = sum(_joins(pieces) for pieces in layout.values())
    sections["scaffolds"]["scaffolded_contigs"] = len(
        {piece[0] for pieces in layout.values() if len({p[0] for p in pieces}) > 1 for piece in pieces}
    )

    import pandas as pd

    tables: dict = {}
    circular: set = set()
    if refined:
        sections["refine"], joins = _refine(output_dir / "refined")
        circular = set(joins[(joins["layout"] == "refined") & (joins["status"] == "closure")]["scaffold"])
        tables["joins"] = joins
    contacts = _contacts(output_dir / "post", sample)
    if contacts is not None:
        sections["contacts"] = contacts
    tables["scaffolds"] = pd.DataFrame(
        {
            "scaffold": [name for name, _length, _gc in scaffolds],
            "length_bp": [length for _name, length, _gc in scaffolds],
            "contigs": pd.Series([contigs_of.get(name) for name, _length, _gc in scaffolds], dtype=object),
            "gc_pct": [gc / length * 100 if length else None for _name, length, gc in scaffolds],
            "circular": pd.Series([(name in circular) if refined else None for name, _length, _gc in scaffolds], dtype=object),
        }
    )
    if steps:
        tables["steps"] = pd.DataFrame(
            {
                "step": [step.step for step in steps],
                "program": [step.program for step in steps],
                "seconds": [step.seconds for step in steps],
            }
        )

    inputs = {"Output directory": str(output_dir)}
    if header.get("fasta"):
        inputs["Contigs"] = header["fasta"]
    if header.get("pairs"):
        inputs["Pairs"] = header["pairs"]
    return Run(
        report=kit.Report(sections=sections, tables=tables),
        figures=_figures(contig_lengths, scaffolds, contigs_of),
        links=_links(output_dir, sample, log, refined),
        inputs=inputs,
    )


def write_report(output_dir: str | os.PathLike, prefix: str | None = None, force: bool = False) -> list[str]:
    """Write the report of the run in *output_dir*, in it: report.txt, report_mqc.yaml, then the page.

    Raises :class:`ReportError` when the sample has a report there already,
    unless *force*, or when :func:`collect` cannot gather the run. Returns the
    paths of the three files, in the order of ``REPORT_FILES``.
    """
    directory, _log, sample = _locate(output_dir, prefix)
    paths = [directory / name for name in kit.report_files(sample)]
    existing = [str(path) for path in paths if path.exists() or path.is_symlink()]
    if existing and not force:
        raise ReportError(f"{', '.join(existing)}: the report of {sample} exists; --force replaces it")
    run = collect(output_dir, prefix)
    return kit.write_report(
        run.report,
        output_dir,
        TOOL,
        figures=run.figures,
        links=run.links,
        inputs=run.inputs,
        page_rows=PAGE_ROWS,
    )
