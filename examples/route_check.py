"""Ask CORRECT / AMBIGUOUS / INCORRECT route questions against a running server.

Usage: python examples/route_check.py [base_url] [workspace_id]
Writes examples/route-check-results.json.
"""

import json
import sys
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
WORKSPACE = sys.argv[2] if len(sys.argv) > 2 else "c0cfdda0-81e3-40da-9a05-9ccc5d92fd29"

CASES = [
    # expected route, question, what a correct answer must contain
    ("CORRECT", "According to the WEF Future of Jobs Report 2025, how many new jobs will be created and how many displaced by 2030?", "170 million created, 92 million displaced"),
    ("CORRECT", "How many AI-cited announced US job cuts did Challenger record for full year 2025?", "54,836"),
    ("CORRECT", "What did Mercer's 2026 survey find about worker concern over AI-driven job loss?", "28% (2024) -> 40% (2026), 12,000 people"),
    ("AMBIGUOUS", "How does the IMF's estimate of jobs exposed to AI compare with Goldman Sachs' 2023 estimate of 300 million jobs exposed to automation?", "IMF ~40% (60% advanced) from PDF; Goldman 300M from web"),
    ("AMBIGUOUS", "When do the EU AI Act high-risk obligations for employment AI apply, and what is the maximum fine for violating them?", "Timeline from PDF; fines (up to EUR 15M / 3%) from web"),
    ("INCORRECT", "Who won the 2022 FIFA World Cup final and what was the score?", "Argentina beat France, 3-3, 4-2 on penalties"),
    ("INCORRECT", "What is the boiling point of water at sea level in Fahrenheit?", "212 F"),
]


def main():
    only = {int(x) for x in sys.argv[3].split(",")} if len(sys.argv) > 3 else None
    results = []
    with httpx.Client(base_url=BASE, timeout=300) as client:
        api = f"/api/workspaces/{WORKSPACE}"
        for n, (expected, question, reference) in enumerate(CASES, 1):
            if only and n not in only:
                continue
            thread = client.post(f"{api}/threads", json={"title": f"route-{n}"}).json()["thread_id"]
            start = time.perf_counter()
            response = client.post(
                f"{api}/threads/{thread}/messages",
                json={
                    "client_message_id": f"route-check-{n}-{int(time.time())}",
                    "question": question,
                    "allow_web": True,
                    "debug": True,
                },
            )
            seconds = round(time.perf_counter() - start, 1)
            body = response.json()
            result = body.get("result", body)
            row = dict(
                n=n,
                expected=expected,
                route=result.get("verdict"),
                route_ok=result.get("verdict") == expected,
                seconds=seconds,
                status=response.status_code,
                question=question,
                reference=reference,
                answer_status=result.get("answer_status"),
                web_status=result.get("web_status"),
                answer=result.get("answer"),
                scores=[round(x["score"], 2) for x in result.get("debug", {}).get("scores", [])],
                sources=[x.get("filename") or x.get("url") for x in result.get("sources", [])],
            )
            results.append(row)
            print(json.dumps(row, ensure_ascii=False, indent=1), flush=True)
    out = Path(__file__).with_name("route-check-results.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
