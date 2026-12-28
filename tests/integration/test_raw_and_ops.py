from pathlib import Path

import pandas as pd
import pytest
import sqlalchemy as sa
from conftest import scratch_database
from sqlalchemy.engine import Connection, Engine

from research_core.data import ops
from research_core.data.raw_store import (
    Batch,
    dataset_batches,
    find_batch,
    get_batch,
    land_frame,
    prune,
    read_frame,
    recent_batch,
    store_files,
)
from research_core.settings import get_settings

pytestmark = pytest.mark.integration


def test_landing_the_same_frame_twice_returns_the_same_batch(conn: Connection, tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    first = land_frame(conn, vendor="sec", dataset="test_frame", source="unit test", frame=frame, raw_dir=tmp_path)
    second = land_frame(conn, vendor="sec", dataset="test_frame", source="unit test", frame=frame, raw_dir=tmp_path)
    assert first.is_new and not second.is_new
    assert first.batch_id == second.batch_id
    assert first.path.exists() and first.path.is_relative_to(tmp_path / "sec" / "test_frame")
    pd.testing.assert_frame_equal(read_frame(get_batch(conn, first.batch_id, raw_dir=tmp_path)), frame)


def _held(conn: Connection, batch: Batch) -> int:
    sql = "SELECT COUNT(*) FROM ingest.raw_file WHERE batch_id = ?"
    return int(conn.exec_driver_sql(sql, (batch.batch_id,)).scalar_one())


def test_a_file_missing_from_the_raw_zone_comes_back_from_the_database(conn: Connection, tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1, 2, 3]})
    landed = land_frame(conn, vendor="nse", dataset="test_kept", source="list 1", frame=frame, raw_dir=tmp_path)
    content = landed.path.read_bytes()
    landed.path.unlink()
    pd.testing.assert_frame_equal(read_frame(get_batch(conn, landed.batch_id, raw_dir=tmp_path)), frame)
    assert landed.path.read_bytes() == content and [p.name for p in landed.path.parent.iterdir()] == [landed.path.name]


def test_a_changed_file_in_the_database_is_refused(conn: Connection, tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [7]})
    landed = land_frame(conn, vendor="nse", dataset="test_changed", source="list 1", frame=frame, raw_dir=tmp_path)
    landed.path.unlink()
    conn.exec_driver_sql("UPDATE ingest.raw_file SET content = 0x00 WHERE batch_id = ?", (landed.batch_id,))
    with pytest.raises(ValueError, match="not the one landed"):
        get_batch(conn, landed.batch_id, raw_dir=tmp_path)
    assert not landed.path.exists()


def test_the_secs_files_stay_out_and_are_asked_again_when_gone(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EQR_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        frame = pd.DataFrame({"fact": [1.0]})
        landed = land_frame(conn, vendor="sec", dataset="test_facts", source="CIK1", frame=frame)
        assert _held(conn, landed) == 0
        assert find_batch(conn, vendor="sec", dataset="test_facts", source="CIK1") is not None
        landed.path.unlink()
        assert find_batch(conn, vendor="sec", dataset="test_facts", source="CIK1") is None  # so it is asked again
        assert recent_batch(conn, vendor="sec", dataset="test_facts", max_age_days=7) is None
        again = land_frame(conn, vendor="sec", dataset="test_facts", source="CIK1", frame=frame)
        assert again.batch_id == landed.batch_id and not again.is_new  # the same answer: the same batch, its file back
        pd.testing.assert_frame_equal(read_frame(again), frame)
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


def test_files_landed_before_the_database_kept_them_are_stored_later(tmp_path: Path) -> None:
    with scratch_database("equity_research_test_raw", tmp_path) as engine:
        with engine.begin() as c:
            batches = {
                (vendor, name): land_frame(
                    c, vendor=vendor, dataset="test_old", source=name, frame=pd.DataFrame({vendor + name: [1]})
                )
                for vendor, name in (("nse", "kept"), ("nse", "gone"), ("nse", "changed"), ("sec", "facts"))
            }
            c.execute(sa.text("DELETE FROM ingest.raw_file"))
        batches["nse", "gone"].path.unlink()
        batches["nse", "changed"].path.write_bytes(b"not what was landed")
        done = store_files(engine, per_transaction=1)
        assert (done.files, done.already) == (1, 0)
        assert done.missing == [batches["nse", "gone"].batch_id]
        assert done.changed == [batches["nse", "changed"].batch_id]
        again = store_files(engine)
        assert (again.files, again.already) == (0, 1)
        with engine.connect() as c:
            assert [_held(c, b) for b in batches.values()] == [1, 0, 0, 0]  # the SEC's is free to download again
            assert len(dataset_batches(c, vendor="nse", dataset="test_old")) == 3


def test_a_second_writer_is_refused(engine: Engine) -> None:
    with ops.job("test_lock_holder", engine) as run:
        with pytest.raises(ops.JobLockedError, match="test_lock_holder"), ops.job("test_second_writer", engine):
            pass
        run.finish(rows=0)
    with engine.begin() as c:  # the test's own job rows
        status = c.execute(sa.text("SELECT status FROM ops.job_run WHERE job = 'test_lock_holder'")).scalars().all()
        c.execute(sa.text("DELETE FROM ops.job_run WHERE job IN ('test_lock_holder', 'test_second_writer')"))
    assert status == ["succeeded"]


def test_the_next_job_of_the_same_process_gets_the_lock(engine: Engine) -> None:
    for name in ("test_first_job", "test_next_job"):  # a refresh runs its loads one after another
        with ops.job(name, engine) as run:
            run.finish(rows=0)
    with engine.begin() as c:
        status = (
            c.execute(
                sa.text(
                    "SELECT status FROM ops.job_run WHERE job IN ('test_first_job', 'test_next_job') ORDER BY run_id"
                )
            )
            .scalars()
            .all()
        )
        c.execute(sa.text("DELETE FROM ops.job_run WHERE job IN ('test_first_job', 'test_next_job')"))
    assert status == ["succeeded", "succeeded"]


def test_pruning_keeps_the_newest_files_and_every_batch_row(conn: Connection, tmp_path: Path) -> None:
    batches = [
        land_frame(
            conn,
            vendor="simfin",
            dataset="test_bulk",
            source=f"copy {i}",
            frame=pd.DataFrame({"x": [i]}),
            raw_dir=tmp_path,
        )
        for i in range(3)
    ]
    policy = {("simfin", "test_bulk"): 2}
    planned = prune(conn, retention=policy, raw_dir=tmp_path, dry_run=True)
    assert [p.batch_id for p in planned] == [batches[0].batch_id] and batches[0].path.exists()  # a dry run: nothing
    removed = prune(conn, retention=policy, raw_dir=tmp_path)
    assert [p.batch_id for p in removed] == [batches[0].batch_id]
    assert not batches[0].path.exists() and batches[1].path.exists() and batches[2].path.exists()
    assert [_held(conn, b) for b in batches] == [0, 1, 1]  # and from the database
    status = conn.exec_driver_sql("SELECT status FROM ingest.batch WHERE batch_id = ?", (batches[0].batch_id,)).scalar()
    assert status == "superseded"  # the row stays: rows loaded from it still name their delivery
    assert prune(conn, retention=policy, raw_dir=tmp_path) == []  # nothing left to do
