"""Tests for instagraal-report: the report of a run (instagraal.report and its CLI).

Most read the run of instagraal-endtoend on the test data that conftest's
``endtoend_run`` makes, in CPU mode, which ran instagraal-report at its end:
tests/data/yeast.report.txt is that run's report.txt. The others read a log and
refine's outputs written here.
"""

import html.parser
import json
import pathlib
import re
import shutil

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from instagraal import _report as kit
from instagraal import report
from instagraal.assembly_stats import compute_assembly_stats
from instagraal.cli import endtoend
from instagraal.cli.report import main
from instagraal.version import __version__ as VERSION

TEST_DATA = pathlib.Path(__file__).parent / "data"
REF_FASTA = TEST_DATA / "yeast.contigs.fa.gz"
#: The report of the test data's run (endtoend_run), as instagraal-endtoend wrote it.
EXPECTED = TEST_DATA / "yeast.report.txt"
SAMPLE = "yeast"
TXT, HTML, MQC = kit.report_files(SAMPLE)

needs_data = pytest.mark.skipif(not REF_FASTA.exists(), reason="Test data files not present")


def _stable(path: pathlib.Path) -> tuple[dict, dict]:
    """report.txt read back, but for what changes from run to run: when the run started and its report was
    written, by which version, the stamp in the log's name, where the steps' programs are installed, and how
    long the steps took."""
    sections, tables = kit.read_txt(path)
    sections["report"].update(instagraal_version=None, written=None)
    sections["report"]["log"] = re.sub(r"_\d{14}\.log$", "_<stamp>.log", sections["report"]["log"])
    sections["run"].update(version=None, started=None)
    for step, command in sections["commands"].items():
        program, _, arguments = command.partition(" ")
        sections["commands"][step] = f"{pathlib.PurePath(program).name} {arguments}"
    tables["steps"]["seconds"] = None
    return sections, tables


def _assert_same_tables(tables: dict, expected: dict) -> None:
    """The tables of two reports are the same, their numbers to 0.1 %: another platform may compute refine's
    scores in another way."""
    assert list(tables) == list(expected)
    for name, table in tables.items():
        wanted = expected[name]
        assert list(table.columns) == list(wanted.columns), name
        assert len(table) == len(wanted), name
        for column in table.columns:
            try:
                values, numbers = pd.to_numeric(table[column]), pd.to_numeric(wanted[column])
            except (TypeError, ValueError):
                assert table[column].tolist() == wanted[column].tolist(), (name, column)
            else:
                assert values.tolist() == pytest.approx(numbers.tolist(), rel=1e-3, nan_ok=True), (name, column)


def _cell(key: str, value: object) -> str | None:
    """A value as read_txt reads back what write_txt wrote of it."""
    text = kit.format_value(key, value)
    return None if text == "NA" else text


class _Links(html.parser.HTMLParser):
    """The links of a page: the href and src of its elements (not the text of its scripts)."""

    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.links += [value for name, value in attrs if name in ("href", "src") and value]


def _figures(page: str) -> dict:
    match = re.search(r'<script id="cx-report-figures" type="application/json">(.*?)</script>', page, re.S)
    assert match, "the page has no figures"
    return json.loads(match[1])


@pytest.fixture
def out(endtoend_run, tmp_path, monkeypatch) -> pathlib.Path:
    """A copy of the run's output directory, out/ in the test's working directory, without the files that
    the report does not read."""
    big = ("*.pairs.gz", "*.mcool", "abs_fragments_contacts_weighted.txt", "refined_genome.fa")
    shutil.copytree(endtoend_run / "out", tmp_path / "out", ignore=shutil.ignore_patterns(*big))
    monkeypatch.chdir(tmp_path)
    return pathlib.Path("out")


def _invoke(*args) -> object:
    return CliRunner().invoke(main, [str(arg) for arg in args])


# ---------------------------------------------------------------------------
# The report of the test data's run
# ---------------------------------------------------------------------------


@needs_data
def test_the_pipeline_writes_the_report_at_its_end(endtoend_run):
    output_dir = endtoend_run / "out"
    for name in (TXT, HTML, MQC):
        assert (output_dir / name).is_file(), name
    (log,) = output_dir.glob("*.log")
    last = log.read_text().splitlines()[-1]
    assert re.search(rf"and the report out/{re.escape(HTML)} after \d+h \d+m \d+s$", last), last
    sections, tables = kit.read_txt(output_dir / TXT)
    assert sections["report"]["log"] == log.name
    assert list(sections["commands"]) == ["endtoend", "pre", "refine", "post", "stats"]
    assert tables["steps"]["program"].tolist() == ["instagraal-pre", "instagraal-refine", "instagraal-post", "instagraal-stats"]
    assert all(float(seconds) > 0 for seconds in tables["steps"]["seconds"])


@needs_data
def test_report_txt_is_the_test_datas(endtoend_run, out):
    """The report of the test data's run is tests/data/yeast.report.txt, but for what changes from run to
    run, as the pipeline wrote it and as instagraal-report writes it again."""
    result = _invoke(out, "--force")
    assert result.exit_code == 0, result.output
    expected, expected_tables = _stable(EXPECTED)
    for path in (endtoend_run / "out" / TXT, out / TXT):
        sections, tables = _stable(path)
        hint = f"if the change is meant, copy {path.resolve()} to tests/data/ (and say so in docs/changelog.md)"
        assert [(name, list(values.items())) for name, values in sections.items()] == [
            (name, list(values.items())) for name, values in expected.items()
        ], hint
        _assert_same_tables(tables, expected_tables)


@needs_data
def test_read_txt_reads_back_what_write_txt_wrote(out, tmp_path):
    run = report.collect(out)
    kit.write_txt(run.report, tmp_path / "report.txt", report.TOOL)
    sections, tables = kit.read_txt(tmp_path / "report.txt")
    assert sections == {
        name: {key: _cell(key, value) for key, value in values.items()} for name, values in run.report.sections.items()
    }
    assert list(tables) == list(run.report.tables) == ["joins", "scaffolds", "steps"]
    for name, table in run.report.tables.items():
        assert tables[name].columns.tolist() == table.columns.tolist(), name
        rows = [
            [None if cell is None else cell.replace(" ", "_") for cell in map(_cell, table.columns, row)]
            for row in table.itertuples(index=False)
        ]
        assert tables[name].values.tolist() == rows, name


@needs_data
def test_the_assembly_is_as_instagraal_stats_counts_it(endtoend_run):
    """The assembly before (read from instagraal-pre's outputs) and after, as instagraal-stats computes them
    from the FASTA files."""
    run = report.collect(endtoend_run / "out")
    for many, one, fasta in (
        ("contigs", "contig", REF_FASTA),
        ("scaffolds", "scaffold", endtoend_run / "out" / "final_genome.fa"),
    ):
        stats, values = compute_assembly_stats(fasta), run.report.sections[many]
        assert values[many] == stats["n_contigs"]
        assert values[f"{many}_bp"] == stats["total_length"]
        for key, stat in (
            ("n50_bp", "n50"),
            ("l50", "l50"),
            ("n90_bp", "n90"),
            ("l90", "l90"),
            ("max_bp", "largest_contig"),
            ("min_bp", "shortest_contig"),
            ("median_bp", "median_length"),
        ):
            assert values[f"{one}_{key}"] == stats[stat], key
        assert values[f"{one}_mean_bp"] == pytest.approx(stats["mean_length"], abs=0.05)
        assert values["gc_pct"] == pytest.approx(stats["gc_content"] * 100, abs=0.01)
    # every contig is in a scaffold of the final assembly, once
    assert run.report.tables["scaffolds"]["contigs"].sum() == run.report.sections["contigs"]["contigs"]


@needs_data
def test_the_mqc_file_is_the_samples_row(endtoend_run):
    output_dir = endtoend_run / "out"
    sections, _tables = kit.read_txt(output_dir / TXT)
    mqc = yaml.safe_load((output_dir / MQC).read_text())
    assert mqc["id"] == "instagraal"
    assert mqc["plot_type"] == "generalstats"
    assert [next(iter(column)) for column in mqc["pconfig"]] == ["contig_n50_bp", "scaffold_n50_bp", "scaffolds"]
    assert mqc["data"] == {
        SAMPLE: {
            "contig_n50_bp": int(sections["contigs"]["contig_n50_bp"]),
            "scaffold_n50_bp": int(sections["scaffolds"]["scaffold_n50_bp"]),
            "scaffolds": int(sections["scaffolds"]["scaffolds"]),
        }
    }


@needs_data
def test_the_page_shows_the_run(endtoend_run):
    output_dir = endtoend_run / "out"
    page = (output_dir / HTML).read_text(encoding="utf-8")
    assert f"<title>instaGRAAL report · {SAMPLE}</title>" in page
    for anchor in ("overview", "assembly", "scaffolds", "joins", "maps", "run", "files"):
        assert f'id="{anchor}"' in page, anchor
    links = _Links()
    links.feed(page)
    local = [link for link in links.links if not link.startswith(("https://", "#"))]
    assert {"final_genome.fa", f"pre/{SAMPLE}_hic_map.png", f"post/{SAMPLE}_scaffolds_binned_10000.png"} <= set(local)
    for link in local:
        assert (output_dir / link).is_file(), link
    figures = _figures(page)
    assert [trace["name"] for trace in figures["plot-nx"]["data"]] == ["Contigs, before", "Scaffolds, after"]
    assert all(len(trace["y"]) == 1001 for trace in figures["plot-nx"]["data"])
    (bars,) = figures["plot-scaffolds"]["data"]
    assert bars["y"] == sorted(bars["y"], reverse=True)
    assert len(bars["y"]) == 16


# ---------------------------------------------------------------------------
# instagraal-report on what a run left
# ---------------------------------------------------------------------------


def test_help_and_version():
    result = _invoke("-h")
    assert result.exit_code == 0, result.output
    assert "OUTPUT_DIR" in result.output and "--prefix" in result.output and "--force" in result.output
    result = _invoke("-V")
    assert result.exit_code == 0 and VERSION in result.output


@needs_data
def test_a_report_is_replaced_only_with_force(out):
    before = (out / TXT).read_text()
    result = _invoke(out)
    assert result.exit_code == 1
    assert "the report of yeast exists; --force replaces it" in result.output
    assert (out / TXT).read_text() == before
    result = _invoke(out, "--force")
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == ["The report of the run:", *(f"  {out / name}" for name in (TXT, HTML, MQC))]


@needs_data
def test_the_prefix_names_a_run_of_the_directory(out):
    for name in (TXT, HTML, MQC):
        (out / name).unlink()
    result = _invoke(out, "--prefix", "other")
    assert result.exit_code == 1
    assert "no run of other" in result.output
    assert not list(out.glob("other.*"))
    result = _invoke(out, "-p", SAMPLE)
    assert result.exit_code == 0, result.output
    assert (out / TXT).is_file()


def test_a_directory_that_holds_no_run(tmp_path):
    result = _invoke(tmp_path)
    assert result.exit_code == 1
    assert "give --prefix" in result.output
    result = _invoke(tmp_path / "missing")
    assert result.exit_code == 2
    with pytest.raises(report.ReportError, match="no such directory"):
        report.collect(tmp_path / "missing")


@needs_data
def test_a_run_that_did_not_end(out):
    (out / "final_genome.fa").unlink()
    (out / "final_info_frags.txt").unlink()
    result = _invoke(out, "--force")
    assert result.exit_code == 1
    assert "is not the output directory of a run of instagraal-endtoend that ended" in result.output
    assert "no final_genome.fa, final_info_frags.txt" in result.output


@needs_data
def test_a_run_without_its_log(out):
    """Without a log, the sample is that of instagraal-pre's contact map, and the report has no run."""
    for log in out.glob("*.log"):
        log.unlink()
    run = report.collect(out)
    assert run.sample == SAMPLE
    assert run.report.sections["report"]["log"] is None
    assert "run" not in run.report.sections and "commands" not in run.report.sections
    assert "steps" not in run.report.tables
    assert "refine" in run.report.sections  # refined/ says the run refined
    result = _invoke(out, "--force")
    assert result.exit_code == 0, result.output
    assert 'id="run"' in (out / HTML).read_text(encoding="utf-8")


@needs_data
def test_an_earlier_runs_refine_is_left_out(out):
    """A run that did not refine, in a directory where an earlier one left refined/, reports no refine."""
    (log,) = out.glob("*.log")
    lines = log.read_text().splitlines(keepends=True)
    log.write_text("".join(line for line in lines if "instagraal-refine" not in line))
    run = report.collect(out)
    assert "refine" not in run.report.sections
    assert "joins" not in run.report.tables
    assert run.report.tables["scaffolds"]["circular"].isna().all()
    assert "refined/junctions.tsv" not in run.links["files"]
    result = _invoke(out, "--force")
    assert result.exit_code == 0, result.output
    assert 'id="joins"' not in (out / HTML).read_text(encoding="utf-8")


@needs_data
def test_a_run_without_post(out):
    shutil.rmtree(out / "post")
    run = report.collect(out)
    assert "contacts" not in run.report.sections
    assert run.links["maps"]["after"] is None and run.links["maps"]["ps"] is None
    result = _invoke(out, "--force")
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# The parts
# ---------------------------------------------------------------------------


def test_the_final_assembly_is_named_as_the_pipeline_names_it():
    assert report.FINAL_GENOME_NAME == endtoend.FINAL_GENOME_NAME
    assert report.FINAL_INFO_FRAGS_NAME == endtoend.FINAL_INFO_FRAGS_NAME


def test_find_log(tmp_path):
    assert report.find_log(tmp_path) is None
    for name in (
        "a.instagraal_20260101000000.log",
        "a.instagraal_20260102000000.log",
        "b.instagraal_20260103000000.log",
        "instagraal_20260104000000.log",
        "instagraal-2026-01-05.log",
        "a.instagraal_2026.log",
    ):
        (tmp_path / name).write_text("")
    (tmp_path / "c.instagraal_20260106000000.log").mkdir()
    assert report.find_log(tmp_path).name == "instagraal_20260104000000.log"
    assert report.find_log(tmp_path, "a").name == "a.instagraal_20260102000000.log"
    assert report.find_log(tmp_path, "c") is None


LOG = """\
## instagraal: v0.3.0 log file
## date: 2026-12-05 10:00:00
## cmd: instagraal-endtoend contigs.fa.gz pairs.gz --enzyme DpnII
## enzyme: DpnII
## mode: mcmc,refine
## cool_name: None
## circular: False
---
2026-12-05,10:00:00 :: INFO :: [1/7] Checking GPU …
2026-12-05,10:00:01 :: INFO ::   Done. (1.0s)
2026-12-05,10:00:01 :: INFO :: [2/7] Running instagraal-pre …
2026-12-05,10:00:01 :: INFO ::   $ /venv/bin/instagraal-pre contigs.fa.gz pairs.gz --enzyme DpnII --output-dir out/pre
2026-12-05,10:00:02 :: INFO :: [1/5] Digesting the contigs
2026-12-05,10:00:09 :: INFO ::   Done. (8.4s)
2026-12-05,10:00:09 :: INFO :: [3/7] Running instagraal …
2026-12-05,10:00:09 :: INFO ::   $ '/my env/bin/instagraal' out/pre contigs.fa.gz out/mcmc --level 4
2026-12-05,10:00:10 :: INFO :: cycle = 1
2026-12-05,10:03:09 :: INFO ::   Done. (180s)
2026-12-05,10:03:09 :: INFO ::   $ 'unclosed
2026-12-05,10:03:09 :: INFO ::   $ /venv/bin/instagraal-report out --prefix sample --force
2026-12-05,10:03:10 :: INFO ::   Done. (0.5s)
Traceback (most recent call last):
2026-12-05,10:03:10 :: INFO ::   $ /venv/bin/instagraal-refine --cool out/pre/sample.cool
2026-12-05,10:03:11 :: ERROR :: Command '/venv/bin/instagraal-refine' returned non-zero exit status 1.
"""


def test_read_run_log(tmp_path):
    path = tmp_path / "sample.instagraal_20261205100000.log"
    path.write_text(LOG, encoding="utf-8")
    header, steps = report.read_run_log(path)
    assert header["mode"] == "mcmc,refine"
    assert steps == [
        report.Step(
            "pre", "instagraal-pre", "/venv/bin/instagraal-pre contigs.fa.gz pairs.gz --enzyme DpnII --output-dir out/pre", 8.4
        ),
        report.Step("mcmc", "instagraal", "'/my env/bin/instagraal' out/pre contigs.fa.gz out/mcmc --level 4", 180.0),
        report.Step("refine", "instagraal-refine", "/venv/bin/instagraal-refine --cool out/pre/sample.cool", None),
    ]
    assert report._run_section(header) == {
        "version": "0.3.0",
        "started": "2026-12-05T10:00:00",
        "enzyme": "DpnII",
        "mode": "mcmc,refine",
        "cool_name": None,
        "circular": False,
    }
    # a header the run did not write leaves the version and the start out
    assert report._run_section({"instagraal": "log file", "date": "yesterday"}) == {"version": None, "started": None}


JUNCTIONS = """\
layout\tscaffold\tend_a\tend_b\tscore\tobs_exp\tcontacts\tstatus
input\tscaffold_1\tc1:R\tc2:L\t50.00\t1.200\t30\tkept
input\tscaffold_1\tc2:R\tc3:L\t2.00\t0.500\t3\tunsupported
input\tscaffold_2\tc4:R\tc5:L\t40.00\t1.000\t20\tcontradicted
input\tscaffold_2\tc5:R\tc6:L\t0.00\t0.000\t0\tunresolved
refined\trefined_scaffold_1\tc1:R\tc2:L\t50.00\t1.200\t30\tjoined
refined\trefined_scaffold_1\tc2:R\tc1:L\t20.00\t0.900\t10\tclosure
refined\trefined_scaffold_2\tc4:R\tc6:L\t35.00\t1.100\t18\tjoined
"""
REFINE_REPORT = """\
instagraal-refine
  binsize 5,000 bp, window 50,000 bp, contigs >= 15,000 bp: 6 of 8; min score 10.0, min margin 2.0
Input layout: 4 joins between contigs >= 15,000 bp
  kept 1, contradicted 1 (an end has a better partner), unsupported 1 (score < 10.0), unresolved 1
Refined: 2 joins (1 new), 3 scaffolds, N50 1,000,000 bp (input N50 600,000 bp)
  second pass over whole scaffolds (200 kb windows): not run (--extend auto: the first pass joined enough)
  contigs < 15,000 bp: 2 (3,000 bp), each a scaffold of its own
Circular scaffolds (>= 500,000 bp, outer ends joined if cycles were allowed): 1
  refined_scaffold_1: 1,000,000 bp, closure score 20.0; recentered on its GC skew: origin at 0 bp, terminus at 500,000 bp
"""


def test_refine_with_an_input_layout(tmp_path):
    (tmp_path / "junctions.tsv").write_text(JUNCTIONS)
    (tmp_path / "refine_report.txt").write_text(REFINE_REPORT)
    section, joins = report._refine(tmp_path)
    assert section == {
        "layout_joins": 4,
        "layout_kept": 1,
        "layout_contradicted": 1,
        "layout_unsupported": 1,
        "layout_unresolved": 1,
        "layout_kept_fraction": 0.25,
        "joins": 2,
        "second_pass": False,
        "second_pass_joins": 0,
        "short_contigs": 2,
        "short_contigs_placed": 0,
        "circular_scaffolds": 1,
        "recentered_scaffolds": 1,
    }
    assert len(joins) == 7


def test_refine_without_its_report(tmp_path):
    refined = "\n".join(line for line in JUNCTIONS.splitlines() if not line.startswith("input")) + "\n"
    (tmp_path / "junctions.tsv").write_text(refined)
    section, _joins = report._refine(tmp_path)
    assert section["layout_joins"] is None and section["layout_kept_fraction"] is None
    assert section["second_pass"] is None
    assert section["short_contigs"] is None and section["short_contigs_placed"] is None
    assert section["joins"] == 2


def test_the_contigs_without_their_gc(tmp_path):
    """pre/'s contigs, and their G+C content only from a fragments_list.txt that has it."""
    (tmp_path / "info_contigs.txt").write_text("contig\tlength\tn_frags\tcumul_length\nc1\t100\t2\t0\nc2\t50\t1\t2\n")
    assert report._contigs(tmp_path) == ([100, 50], None)
    (tmp_path / "fragments_list.txt").write_text("id\tchrom\tstart_pos\tend_pos\tsize\n1\tc1\t0\t100\t100\n")
    assert report._contigs(tmp_path) == ([100, 50], None)
    (tmp_path / "fragments_list.txt").write_text(
        "id\tchrom\tstart_pos\tend_pos\tsize\tgc_content\n1\tc1\t0\t100\t100\t0.5\n2\tc2\t0\t50\t50\t0.2\n"
    )
    assert report._contigs(tmp_path) == ([100, 50], pytest.approx(60 / 150))


def test_nx():
    assert report._nx([]) == []
    assert report._nx([10]) == [10] * 1001
    curve = report._nx([4, 6, 0])
    assert curve[0] == curve[600] == 6
    assert curve[601] == curve[1000] == 4
