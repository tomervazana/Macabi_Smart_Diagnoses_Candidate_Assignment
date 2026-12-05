"""Call the running API and print the result with Hebrew intact.

Why this exists: on Windows, piping `curl.exe | python` through PowerShell mangles the
response twice over. PowerShell decodes the bytes, re-encodes them to `$OutputEncoding`
(which defaults to ASCII in PowerShell 5.1, turning every Hebrew character into `?`),
and prepends a UTF-8 BOM that then breaks the JSON parser. This script does the request
itself, so no shell sits between the API and the output.

    python scripts/predict.py examples/visit.json
    python scripts/predict.py examples/visit_multi.json --detail
    python scripts/predict.py --note "סיבת הפנייה: כאב בכתף ימין." --sex M --age 55
    python scripts/predict.py examples/visit.json --raw      # pretty-printed JSON

Defaults to http://localhost:8000; override with --url or C2D_API_URL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def _force_utf8_stdout() -> None:
    """Windows consoles default to a legacy codepage that cannot hold Hebrew."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def post(url: str, payload: dict, timeout: float = 60.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json; charset=utf-8"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def render(result: dict, detail: bool) -> None:
    print(f"visit {result.get('visit_id', '?')}  |  "
          f"{result.get('n_problem_blocks', '?')} problem block(s)")
    if result.get("filtered_implausible"):
        print(f"  filtered as impossible for this patient: "
              f"{', '.join(result['filtered_implausible'])}")
    if not result.get("predictions"):
        print("  (no suggestions)")
        return
    for i, p in enumerate(result["predictions"], start=1):
        print(f"\n  {i}. {p['code']}   score {p['score']}")
        print(f"     evidence : {p['evidence']}")
        if not detail:
            continue
        print(f"     block    : {p.get('block_index')}   via {p.get('channel')}")
        if p.get("matched_term"):
            print(f"     matched  : {p['matched_term'][:76]}")
        d = p.get("detail") or {}
        if d.get("channel_scores"):
            print(f"     channels : {d['channel_scores']}")
        if d.get("terminology_english"):
            print(f"     icd desc : {d['terminology_english'][:70]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("payload", nargs="?", help="JSON request file, e.g. examples/visit.json")
    ap.add_argument("--note", help="note text instead of a file")
    ap.add_argument("--visit-id", default="ADHOC")
    ap.add_argument("--sex", default="")
    ap.add_argument("--age", type=int)
    ap.add_argument("--detail", action="store_true", help="show channel provenance")
    ap.add_argument("--segment", action="store_true", help="call /segment instead")
    ap.add_argument("--raw", action="store_true", help="print the JSON response verbatim")
    ap.add_argument("--url", default=os.environ.get("C2D_API_URL", "http://localhost:8000"))
    args = ap.parse_args(argv)

    _force_utf8_stdout()

    if args.payload:
        payload = json.loads(open(args.payload, encoding="utf-8-sig").read())
    elif args.note:
        payload = {"visit_id": args.visit_id, "note_text": args.note}
        if args.sex:
            payload["sex"] = args.sex
        if args.age is not None:
            payload["age"] = args.age
    else:
        ap.error("give a JSON file or --note")

    endpoint = "/segment" if args.segment else "/predict"
    url = f"{args.url.rstrip('/')}{endpoint}"
    if args.detail and not args.segment:
        url += "?detail=true"

    try:
        result = post(url, payload)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"cannot reach {url}: {e.reason}\n"
              f"is the container up?  docker compose ps", file=sys.stderr)
        return 1

    if args.raw or args.segment:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        render(result, args.detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
