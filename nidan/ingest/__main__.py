"""Command line for replaying RCAEval incidents into Prometheus, Tempo and Splunk on demand.

    python -m nidan.ingest catalog                  # number the incidents once (writes data/live/)
    python -m nidan.ingest trust-splunk             # Splunk Cloud trial only: pin its HEC certificate
    python -m nidan.ingest replay INC-076 --dry-run # what would be sent, and when; sends nothing
    python -m nidan.ingest replay INC-076           # play it live into all three tools now
    python -m nidan.ingest replay --resume INC-076-20261126T1003
    python -m nidan.ingest status
    python -m nidan.ingest verify INC-076-20261126T1003 --show-queries
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from nidan.ingest import schedule as timeline
from nidan.ingest import upload


def _catalog(args: argparse.Namespace) -> int:
    catalog = timeline.build_catalog(args.root)
    catalog_path, incidents_path = timeline.save_catalog(catalog)
    multi = [slot for slot in catalog.cases if slot.has_logs or slot.has_traces]
    print(f"{len(catalog.cases)} incidents; {len(multi)} with logs and/or traces: "
          f"{', '.join(slot.incident for slot in multi)}")
    for namespace, ids in catalog.splunk_ids.items():
        print(f"splunk ids for {namespace}: {len(ids)} services")
    print(f"wrote {catalog_path} (private: holds the answers) and {incidents_path} (agent-safe)")
    return 0


def _replay(args: argparse.Namespace) -> int:
    if args.resume:
        run = upload.Run.load(args.resume)
    elif args.incident:
        catalog = timeline.load_catalog()
        case = catalog.case(args.incident)
        slot = timeline.replay_slot(case, int(time.time() * timeline.NS_PER_S), lead_s=args.lead_seconds)
        run = upload.new_run(slot, catalog.splunk_ids.get(case.namespace, {}))
    else:
        print("give an incident (e.g. INC-076) or --resume RUN_ID", file=sys.stderr)
        return 2
    slot = run.slot
    tools = tuple(tool for tool in upload.TOOLS if upload.applies(tool, slot))
    minutes = (slot.slot_end_ns - slot.slot_start_ns) / timeline.MINUTE_NS
    print(f"{run.run_id}: {slot.incident} [{slot.namespace}] signals {', '.join(slot.signals)}")
    print(f"  plays {timeline.iso(slot.slot_start_ns)} -> {timeline.iso(slot.slot_end_ns)} UTC ({minutes:.1f} min)")
    if args.dry_run:
        for tool in tools:
            items = upload.slices(tool, slot, run.splunk_ids)
            print(f"  {tool:<10} {sum(item.count for item in items):>9,} records in {len(items):>4} timed requests")
        print("  dry run: nothing sent, nothing saved")
        return 0
    if not args.resume:
        run.save()
    print(f"  sending to: {', '.join(tools)}  (Ctrl+C stops; resume with --resume {run.run_id})")
    try:
        upload.replay(run, tools, splunk_daily_mb=args.splunk_daily_mb)
    except KeyboardInterrupt:
        print(f"stopped. Resume within ~2 hours with: python -m nidan.ingest replay --resume {run.run_id}")
        return 130
    print(f"{run.run_id} finished. Check it with: python -m nidan.ingest verify {run.run_id} --show-queries")
    return 0


def _trust_splunk(args: argparse.Namespace) -> int:
    from nidan.config.settings import settings

    pem, digest = upload.fetch_server_certificate(settings.splunk_hec_url)
    path = upload.splunk_certificate_path()
    print(f"Splunk HEC at {upload.urlsplit(settings.splunk_hec_url).netloc} presents a certificate with")
    print(f"  SHA-256 fingerprint {digest}")
    if path.is_file() and upload.fingerprint(path.read_text(encoding="utf-8")) != digest and not args.replace:
        print(f"This differs from the certificate pinned in {path}. A changed certificate can mean the stack was "
              "rebuilt, or that someone is intercepting the connection. Check, then re-run with --replace.",
              file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pem, encoding="utf-8")
    print(f"pinned: saved to {path}. Splunk uploads now accept this exact certificate and no other.")
    return 0


def _status(_: argparse.Namespace) -> int:
    replays = upload._read(upload.REPLAYS_FILE, [])
    if not replays:
        print("no replays yet")
        return 0
    for entry in replays:
        run = upload.Run.load(entry["run_id"])
        parts = []
        for tool in upload.TOOLS:
            if upload.applies(tool, run.slot):
                progress = run.progress(tool)
                parts.append(f"{tool} {int(progress['records']):,}{' done' if progress['done'] else ''}")
        print(f"{entry['run_id']} [{entry['namespace']}] {entry['window_start']} -> {entry['window_end']}: "
              + "; ".join(parts))
    return 0


def _verify(args: argparse.Namespace) -> int:
    run = upload.Run.load(args.run)
    expected = int(run.progress("prometheus")["records"])
    with httpx.Client(timeout=60.0) as client:
        found = upload.prometheus_samples(run.slot, client)
    if found is None:
        verdict = "not checked (the Prometheus token cannot read)"
    else:
        verdict = "PASS" if found == expected and expected > 0 else "FAIL"
    print(f"{run.run_id} prometheus: sent {expected:,}, found {'-' if found is None else f'{found:,}'} -> {verdict}")
    for tool in ("tempo", "splunk"):
        if upload.applies(tool, run.slot):
            print(f"{run.run_id} {tool}: sent {int(run.progress(tool)['records']):,} (all accepted by the tool)")
    if args.show_queries:
        for line in upload.manual_checks(run.slot):
            print(f"    {line}")
    return 1 if verdict == "FAIL" else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nidan.ingest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    catalog = commands.add_parser("catalog", help="number the incidents and fix Splunk ids (run once)")
    catalog.add_argument("--root", default="data/rcaeval")
    catalog.set_defaults(handler=_catalog)

    replay = commands.add_parser("replay", help="play one incident live into all three tools")
    replay.add_argument("incident", nargs="?", help="incident number, e.g. INC-076")
    replay.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted replay")
    replay.add_argument("--dry-run", action="store_true")
    replay.add_argument("--lead-seconds", type=int, default=30, help="minimum wait before the incident starts")
    replay.add_argument("--splunk-daily-mb", type=int, default=4500,
                        help="stop Splunk at this many MB per UTC day (Splunk Cloud trial: 5 GB/day)")
    replay.set_defaults(handler=_replay)

    trust = commands.add_parser("trust-splunk", help="pin the certificate a Splunk Cloud trial's HEC presents")
    trust.add_argument("--replace", action="store_true", help="accept a certificate that differs from the pinned one")
    trust.set_defaults(handler=_trust_splunk)

    status = commands.add_parser("status", help="replays and what each tool has accepted")
    status.set_defaults(handler=_status)

    verify = commands.add_parser("verify", help="read Prometheus back; print checks for Tempo and Splunk")
    verify.add_argument("run")
    verify.add_argument("--show-queries", action="store_true")
    verify.set_defaults(handler=_verify)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (upload.UploadError, FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
