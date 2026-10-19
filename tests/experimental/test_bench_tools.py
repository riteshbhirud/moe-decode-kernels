from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
gates = pytest.importorskip("gates")
common = pytest.importorskip("common")


def _row(backend, M, us, shape="S", pct=None):
    return dict(shape=shape, backend=backend, M=M, median_us=us, status="ok",
                cache="cold", routing="random", pct_measured_peak=pct)


def test_stats_quantiles():
    st = common.stats([float(i) for i in range(1, 102)])
    assert st["median_us"] == 51 and st["p10_us"] == 11 and st["p90_us"] == 91


def test_g0_pass_tie_loss_and_missing():
    win = [_row("triton_decode_w4a16", M, 10.0) for M in gates.G0_MS]
    win += [_row("vllm_marlin_w4a16", M, 12.0) for M in gates.G0_MS]
    assert gates.evaluate(win, 0.02)["S"]["G0"]["verdict"] == "PASS"
    tie = [dict(r) for r in win]
    tie[-1]["median_us"] = 10.1
    assert gates.evaluate(tie, 0.02)["S"]["G0"]["verdict"] == "FAIL"
    assert gates.evaluate(win[:-1], 0.02)["S"]["G0"]["verdict"] == "INCOMPLETE"


def test_g1_threshold():
    rows = [_row("flashinfer_frost_bf16", M, 1.0, pct=90.0) for M in range(1, 9)]
    assert gates.evaluate(rows, 0.02)["S"]["G1"]["verdict"] == "PASS"
    rows[3]["pct_measured_peak"] = 70.0
    assert gates.evaluate(rows, 0.02)["S"]["G1"]["verdict"] == "FAIL"


def test_g3_marlin_failure_detected():
    rows = [_row("vllm_marlin_w4a16", 1, 5.0),
            dict(shape="S", backend="vllm_marlin_w4a16", M=4, status="error", error="IMA")]
    assert gates.evaluate(rows, 0.02)["S"]["G3"]["verdict"] == "FAIL"


def test_report_on_dry_run_output(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    bench_moe = pytest.importorskip("bench_moe")
    report = pytest.importorskip("report")
    monkeypatch.setenv("MOE_DECODE_OUT", str(tmp_path))
    plan = tmp_path / "results" / "bench_moe" / "dry.json"
    assert bench_moe.main(["--dry-run", "--M", "1", "2", "--out", str(plan)]) == 0
    out = tmp_path / "report"
    assert report.main([str(plan), "--out-dir", str(out)]) == 0
    md = next(out.glob("*_summary.md")).read_text()
    assert "planned" in md and "triton_decode_w4a16" in md
    png = next(out.glob("*_roofline.png"))
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    rows = report.summarize(report.load([plan]))
    assert rows and all(r["tflops"] is None for r in rows)


def test_report_flops_from_shape_name():
    report = pytest.importorskip("report")
    assert report.flops({"shape": "E64_N1408_H2048_k6", "M": 2}) == 2.0 * 2 * 6 * 3 * 1408 * 2048


def test_report_bytes_read():
    report = pytest.importorskip("report")
    n = 3 * 1408 * 2048
    b = report.bytes_read("E64_N1408_H2048_k6", "w4a16", 1, 6)
    assert b["weights"] == 6 * n / 2 and b["scales"] == 6 * n / 128 * 2
    assert b["activations"] == 6 * (2 * 2048 + 2 * 1408 + 4 * 2048)
    assert b["total"] == b["weights"] + b["scales"] + b["activations"]
    assert report.bytes_read("E64_N1408_H2048_k6", "bf16", 1, 6)["weights"] == 6 * n * 2


def test_report_expert_reads_per_backend():
    report = pytest.importorskip("report")
    ids = [0] * 9 + [1, 2, 3]  # expert 0 takes 9 tokens
    reads = lambda b, M=2, d=4, i=ids: report.expert_read_range(b, 64, 6, M, d, i)  # noqa: E731
    assert reads("triton_decode_w4a16") == (4, 4)
    assert reads("vllm_marlin_w4a16") == (5, 5)  # two blocks of 8 for expert 0
    assert reads("flashinfer_frost_bf16") == (12, 12)
    assert reads("vllm_triton_bf16") == (12, 12)  # M*k*4 <= E: one read per pair
    assert reads("vllm_triton_bf16", M=3) == (4, 4)  # aligned, blocks of 16
    assert reads("flashinfer_frost_bf16[patched]") == (4, 12)
    assert reads("vllm_marlin_w4a16", M=32, d=60, i=None) == (60, 192)


def test_report_flags():
    report = pytest.importorskip("report")
    base = dict(shape="E64_N1408_H2048_k6", fmt="w4a16", backend="triton_decode_w4a16", M=1,
                status="ok", median_us=100.0, distinct_experts=6, weights="synthetic")
    run = dict(_path="x", copy_bw={"peak_measured_gbps": 1000.0}, args={}, rows=[
        dict(base, cache="cold", n=200), dict(base, cache="cold", n=5),
        dict(base, cache="warm", n=200), dict(base, cache="cold", n=200, median_us=10.0)])
    rows = report.summarize([run])
    assert sorted(r["flags"] for r in rows) == ["", "c", "o", "r"]
    ok = next(r for r in rows if r["flags"] == "")
    assert ok["pct_copy_bw"] == pytest.approx(100 * ok["bytes_read"]["total"] / 1e-4 / 1e9 / 1000)
