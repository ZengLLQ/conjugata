"""Integration tests for CLI subcommands, strict 7-bit ASCII output, and benchmarks."""

from __future__ import annotations

import pytest

from conjugata.benchmarks import run_all_benchmarks
from conjugata.cli import main
from conjugata.workflows import run_conjugation_and_analytics


def test_all_10_quantitative_benchmarks_pass() -> None:
    suite = run_all_benchmarks()
    assert len(suite.results) == 10
    assert suite.all_passed, f"Failed benchmarks: {[b for b in suite.results if not b.passed]}"


def test_conjugation_analytics_end_to_end() -> None:
    pkg = run_conjugation_and_analytics("trastuzumab", "mc_ggfg", "dxd")
    assert 2.0 < pkg.conjugation.mean_dar < 7.0
    assert pkg.hic.fit_rmse < 0.03
    assert pkg.lcms.fit_r2 > 0.95
    assert 0.0 < pkg.sec_mals.hmw_frac < 0.2


@pytest.mark.parametrize(
    "argv",
    [
        ["payloads"],
        ["conjugate", "--mab", "trastuzumab", "--linker", "mc_vc_pabc", "--payload", "mmae"],
        [
            "bystander", "--mab", "trastuzumab", "--linker", "mc_ggfg",
            "--payload", "dxd", "--shells", "12", "--hours", "48",
        ],
        ["pbpk", "--cycles", "1", "--dose-mg-kg", "5.4"],
        ["ssa", "--cells", "30", "--hours", "24", "--seed", "3"],
        ["plant", "--inject-breach", "--tamper-test"],
        ["calibrate", "--starts", "2", "--seed", "42"],
        ["optimize", "--pop", "16", "--generations", "4", "--sobol-n", "32", "--seed", "42"],
        ["benchmark"],
    ],
)
def test_cli_subcommands_exit_zero_and_strict_ascii(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(argv)
    out = capsys.readouterr().out
    assert rc == 0
    # Guarantee zero non-ASCII bytes so Windows cp1252 consoles never crash
    out.encode("ascii")
    assert len(out) > 40
