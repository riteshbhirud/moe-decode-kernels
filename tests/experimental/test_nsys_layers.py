"""bench/nsys_layers.py on a hand-built nsys export."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import nsys_layers as NL  # noqa: E402


def test_union():
    assert NL.union([(0, 10), (5, 15), (20, 30)]) == 25
    assert NL.union([]) == 0


def test_attribution_by_launching_thread_and_time(tmp_path):
    db = tmp_path / "t.sqlite"
    c = sqlite3.connect(db)
    c.executescript("""
    create table StringIds (id integer, value text);
    insert into StringIds values (1, 'cuLaunchKernel'), (2, 'kA'), (3, 'kB'), (4, 'cudaMemsetAsync');
    create table NVTX_EVENTS (start int, end int, text text, textId int, globalTid int);
    insert into NVTX_EVENTS values (0, 100000, 'decode step', null, 7),
        (1000, 11000, 'layer L1', null, 7), (2000, 9000, 'experts L1', null, 7);
    create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, globalTid int,
                                              correlationId int, nameId int);
    insert into CUPTI_ACTIVITY_KIND_RUNTIME values (2500, 2600, 7, 1, 1), (3000, 3100, 7, 2, 1),
        (3500, 3600, 7, 3, 4), (3600, 3700, 8, 4, 1), (12000, 12100, 7, 5, 1);
    create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, correlationId int, shortName int);
    insert into CUPTI_ACTIVITY_KIND_KERNEL values (4000, 6000, 1, 2), (5000, 7000, 2, 3),
        (4000, 9000, 4, 2), (13000, 14000, 5, 3);
    create table CUPTI_ACTIVITY_KIND_MEMSET (start int, end int, correlationId int);
    insert into CUPTI_ACTIVITY_KIND_MEMSET values (7000, 8000, 3);
    """)
    c.commit()
    meta = tmp_path / "m.json"
    meta.write_text(json.dumps({"env": {"slurm_job_id": "x"}, "captured_step_ms": 0.1}))
    out = tmp_path / "o.json"
    assert NL.main([str(db), "--meta", str(meta), "--out", str(out)]) == 0
    rows = {r["range"]: r for r in json.loads(out.read_text())["rows"]}
    e = rows["experts"]  # thread 8's kernel and the launch after the range are not its own
    assert (e["wall_us"], e["gpu_busy_us"], e["kernel_us"], e["kernels"], e["gpu_ops"]) == (
        7.0, 4.0, 4.0, 2, 3)
    assert e["launch_calls"] == 3 and abs(e["overhead_us"] - 3.0) < 1e-9
    assert rows["step"]["gpu_busy_us"] == 5.0
    tl = [(x["api"], x["since_previous_us"], x["in_call_us"]) for x in e["cpu_timeline"]]
    assert tl == [("cuLaunchKernel", 0.5, 0.1), ("cuLaunchKernel", 0.4, 0.1),
                  ("cudaMemsetAsync", 0.4, 0.1), ("range end", 5.4, 0.0)]
