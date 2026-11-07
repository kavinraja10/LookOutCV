"""The ``lookoutcv`` command: export, inspect and compact model logs."""
import argparse
import hashlib
import json
import os
import sqlite3
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from look_out_cv._utils import _live_segments, compact


def _sql_type(dtype):
    if pa.types.is_integer(dtype):
        return "INTEGER"
    if pa.types.is_floating(dtype):
        return "REAL"
    if pa.types.is_boolean(dtype):
        return "BOOLEAN"
    return "TEXT"


def _ensure_table(conn, table, columns):
    existing = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
    if not existing:
        cols = ", ".join(f'"{name}" {sql_type}' for name, sql_type in columns.items())
        conn.execute(f'CREATE TABLE "{table}" ({cols}, PRIMARY KEY (device_id, row_id))')
        return
    for name, sql_type in columns.items():
        if name not in existing:
            conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {sql_type}')


def _send_sqlite(conn, table, segment, model_name, device_id):
    data = pq.read_table(segment)
    columns = {"device_id": "TEXT", "row_id": "TEXT", "model_name": "TEXT"}
    for field in data.schema:
        columns.setdefault(field.name, _sql_type(field.type))
    _ensure_table(conn, table, columns)

    sent = skipped = 0
    for row in data.to_pylist():
        row["model_name"] = model_name
        if device_id is not None:
            row["device_id"] = device_id
        names = ", ".join(f'"{c}"' for c in row)
        marks = ", ".join("?" * len(row))
        cur = conn.execute(
            f'INSERT OR IGNORE INTO "{table}" ({names}) VALUES ({marks})',
            list(row.values()),
        )
        if cur.rowcount:
            sent += 1
        else:
            skipped += 1
    conn.commit()
    return sent, skipped


def _send_jsonl(segment, out):
    rows = pq.read_table(segment).to_pylist()
    for row in rows:
        out.write(json.dumps(row, default=str) + "\n")
    return len(rows), 0


def _cursor_file(model_dir, destination):
    # One cursor per destination, so exporting to two places doesn't interfere.
    digest = hashlib.sha1(destination.encode("utf-8")).hexdigest()[:8]
    return os.path.join(model_dir, f".export_{digest}.cursor")


def _archive(segment):
    archive_dir = os.path.join(os.path.dirname(segment), "archive")
    os.makedirs(archive_dir, exist_ok=True)
    os.replace(segment, os.path.join(archive_dir, os.path.basename(segment)))


def _export(args):
    dest = args.to
    is_sqlite = dest.startswith("sqlite:///")
    if not is_sqlite and dest not in ("jsonl", "jsonl://-"):
        print(f"Unsupported destination: {dest}", file=sys.stderr)
        return 2
    # for jsonl, stdout carries the rows, so the summary goes to stderr
    report = sys.stdout if is_sqlite else sys.stderr

    model_dir = os.path.join(args.logs_dir, args.model)
    cursor_file = _cursor_file(model_dir, dest)
    last = ""
    if os.path.exists(cursor_file):
        with open(cursor_file, encoding="utf-8") as f:
            last = f.read().strip()

    pending = [s for s in _live_segments(model_dir) if os.path.basename(s) > last]
    if not pending:
        print(f"No new segments for model '{args.model}'.", file=report)
        return 0

    conn = sqlite3.connect(dest[len("sqlite:///"):]) if is_sqlite else None
    sent = skipped = 0
    try:
        for segment in pending:
            if conn is not None:
                s, k = _send_sqlite(conn, args.table, segment, args.model, args.device_id)
            else:
                s, k = _send_jsonl(segment, sys.stdout)
            sent += s
            skipped += k
            with open(cursor_file, "w", encoding="utf-8") as f:
                f.write(os.path.basename(segment))
            if args.prune_after_ack:
                _archive(segment)
    except Exception as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if conn is not None:
            conn.close()

    print(f"segments sent={len(pending)} rows sent={sent} rows skipped={skipped}", file=report)
    return 0


def _inspect(args):
    segments = _live_segments(os.path.join(args.logs_dir, args.model))
    rows = 0
    min_ts = max_ts = None
    for segment in segments:
        f = pq.ParquetFile(segment)
        rows += f.metadata.num_rows
        if "ts" not in f.schema_arrow.names:
            continue
        lo, hi = pc.min_max(f.read(columns=["ts"])["ts"]).values()
        if lo.is_valid:
            min_ts = lo.as_py() if min_ts is None else min(min_ts, lo.as_py())
            max_ts = hi.as_py() if max_ts is None else max(max_ts, hi.as_py())

    size = sum(os.path.getsize(s) for s in segments)
    print(
        f"model={args.model} segments={len(segments)} rows={rows} "
        f"min_ts={min_ts} max_ts={max_ts} bytes={size}"
    )
    return 0


def _compact(args):
    before = len(_live_segments(os.path.join(args.logs_dir, args.model)))
    after = compact(args.logs_dir, args.model, min_segments=args.min_segments)
    print(f"segments before={before} segments after={after}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="lookoutcv")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("export", help="send new log segments to sqlite or stdout")
    p.add_argument("model")
    p.add_argument("--to", required=True, help="sqlite:///path.db or jsonl")
    p.add_argument("--logs-dir", default="lookout_cv_logs")
    p.add_argument("--device-id", help="override the device_id stored in the rows")
    p.add_argument("--table", default="cv_logs")
    p.add_argument("--prune-after-ack", action="store_true",
                   help="move each segment to archive/ once it has been sent")
    p.set_defaults(func=_export)

    p = sub.add_parser("inspect", help="show segment count, rows and time range")
    p.add_argument("model")
    p.add_argument("--logs-dir", default="lookout_cv_logs")
    p.set_defaults(func=_inspect)

    p = sub.add_parser("compact", help="merge old segments into one file")
    p.add_argument("model")
    p.add_argument("--logs-dir", default="lookout_cv_logs")
    p.add_argument("--min-segments", type=int, default=20)
    p.set_defaults(func=_compact)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
