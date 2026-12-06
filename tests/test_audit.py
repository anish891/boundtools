from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from boundtools import GENESIS_HASH, AuditLog
from boundtools.audit import AuditEntry


def make_log() -> AuditLog:
    log = AuditLog()
    for i in range(3):
        log.append({"seq": i, "tool": "t", "args": {"x": i}})
    return log


def test_empty_log_head_is_genesis() -> None:
    assert AuditLog().head == GENESIS_HASH
    assert AuditLog().verify() is None


def test_intact_chain_verifies() -> None:
    log = make_log()
    assert log.verify() is None
    assert log[1].prev_hash == log[0].hash
    assert log.head == log[2].hash


def test_modified_record_is_detected() -> None:
    log = make_log()
    tampered = list(log)
    tampered[1] = replace(tampered[1], record={**tampered[1].record, "args": {"x": 999}})
    assert AuditLog(tampered).verify() == 1


def test_deleted_record_is_detected() -> None:
    entries = list(make_log())
    del entries[1]
    assert AuditLog(entries).verify() == 1


def test_reordered_records_are_detected() -> None:
    entries = list(make_log())
    entries[0], entries[1] = entries[1], entries[0]
    assert AuditLog(entries).verify() == 0


def test_appended_record_is_isolated_from_caller_mutation() -> None:
    log = AuditLog()
    record = {"args": {"x": 1}}
    log.append(record)
    record["args"]["x"] = 2
    assert log.verify() is None


def test_jsonl_round_trip(tmp_path: Path) -> None:
    log = make_log()
    path = tmp_path / "audit.jsonl"
    log.to_jsonl(path)
    loaded = AuditLog.from_jsonl(path)
    assert loaded.verify() is None
    assert loaded.head == log.head
    assert [e.record for e in loaded] == [e.record for e in log]


def test_entries_are_frozen() -> None:
    entry = make_log()[0]
    assert isinstance(entry, AuditEntry)
    try:
        entry.hash = "x"  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("AuditEntry should be immutable")
