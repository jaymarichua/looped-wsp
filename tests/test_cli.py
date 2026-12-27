"""CLI subcommands and inspection output."""

from __future__ import annotations

from looped_wsp.cli import main


def test_inspect_maze(capsys) -> None:
    assert main(["inspect", "--program", "maze"]) == 0
    out = capsys.readouterr().out
    assert "d_model: 35" in out
    assert "n_heads: 4" in out
    assert "parameters:" in out
    assert "head 0:" in out


def test_inspect_taint_and_parity(capsys) -> None:
    assert main(["inspect", "--program", "taint"]) == 0
    taint_out = capsys.readouterr().out
    assert "program: taint" in taint_out
    assert main(["inspect", "--program", "parity"]) == 0
    parity_out = capsys.readouterr().out
    assert "program: parity" in parity_out


def test_solve_maze_cli(capsys) -> None:
    assert main(["solve-maze", "--size", "11", "--seed", "42"]) == 0
    out = capsys.readouterr().out
    assert "oracle_match: yes" in out
    assert "S" in out
    assert "G" in out
    assert "o" in out


def test_check_taint_cli(capsys) -> None:
    assert main(["check-taint", "--example", "iam_passrole"]) == 0
    out = capsys.readouterr().out
    assert "worker_admin_policy" in out
    assert "oracle_match: yes" in out
    assert main(["check-taint", "--example", "iam_passrole_boundary"]) == 0
    blocked = capsys.readouterr().out
    assert "unreachable sinks:" in blocked
    assert "worker_admin_policy" in blocked


def test_bench_cli(capsys) -> None:
    assert main(["bench"]) == 0
    out = capsys.readouterr().out
    assert "maze" in out
    assert "taint" in out
    assert "parity" in out
    assert "100.0%" in out
