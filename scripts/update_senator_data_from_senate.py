"""Refresh senator fact files from the official Senate contact XML.

The script is intentionally dry-run by default. Use --write after reviewing the
summary to overwrite data/senators.xml, data/senators.txt, data/senator_fact.txt,
and data/verified_senator_kb.jsonl.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.verified_senators import build_verified_senator_kb  # noqa: E402


SENATE_CONTACT_XML_URL = "https://www.senate.gov/general/contact_information/senators_cfm.xml"


def clean_text(text: str | None) -> str:
    return " ".join((text or "").split())


def party_code(value: str) -> str:
    normalized = clean_text(value).lower()
    if normalized in {"d", "democrat", "democratic"}:
        return "D"
    if normalized in {"r", "republican", "gop"}:
        return "R"
    if normalized in {"i", "independent"}:
        return "I"
    return clean_text(value)


def class_name(value: str) -> str:
    normalized = clean_text(value).upper()
    if "III" in normalized or normalized == "3":
        return "Class III"
    if "II" in normalized or normalized == "2":
        return "Class II"
    if "I" in normalized or normalized == "1":
        return "Class I"
    return clean_text(value)


def read_state_table(data_dir: Path) -> tuple[dict[str, str], list[str]]:
    state_name_by_code = {}
    state_order = []
    for raw_line in (data_dir / "state.txt").read_text(encoding="utf-8").splitlines():
        fields = raw_line.split("\t")
        if len(fields) < 3:
            continue
        state_name = clean_text(fields[0])
        state_code = clean_text(fields[2])
        state_name_by_code[state_code] = state_name
        state_order.append(state_code)
    return state_name_by_code, state_order


def download_xml(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "NEWSRC senator data refresh"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def parse_members(xml_text: str) -> list[dict[str, str]]:
    root = ET.fromstring(xml_text)
    members = []
    for member in root.findall(".//member"):
        first_name = clean_text(member.findtext("first_name"))
        last_name = clean_text(member.findtext("last_name"))
        state_code = clean_text(member.findtext("state"))
        party = party_code(member.findtext("party") or "")
        office_class = class_name(member.findtext("class") or "")
        if not (first_name and last_name and state_code and party and office_class):
            continue
        members.append(
            {
                "first_name": first_name,
                "last_name": last_name,
                "full_name": clean_text(f"{first_name} {last_name}"),
                "fact_name": clean_text(f"{last_name} {first_name}"),
                "state_code": state_code,
                "party_code": party,
                "office_class": office_class,
            }
        )
    return members


def senator_names(members: Iterable[dict[str, str]]) -> list[str]:
    return sorted(member["full_name"] for member in members)


def senator_fact_lines(
    members: Iterable[dict[str, str]],
    state_name_by_code: dict[str, str],
    state_order: list[str],
) -> list[str]:
    grouped = defaultdict(list)
    for member in members:
        grouped[member["state_code"]].append(member)

    lines = []
    for state_code in state_order:
        state_members = grouped.get(state_code, [])
        if not state_members:
            continue
        state_name = state_name_by_code.get(state_code, state_code)
        state_members = sorted(state_members, key=lambda item: item["last_name"])
        people = [
            f"{member['fact_name']} ({member['party_code']}-{state_code})"
            for member in state_members
        ]
        if len(people) == 1:
            people_text = people[0]
        else:
            people_text = f"{', '.join(people[:-1])} and {people[-1]}"
        lines.append(f"The U.S. senators for {state_name} are {people_text}.")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--url", default=SENATE_CONTACT_XML_URL)
    parser.add_argument("--source-file", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--no-rebuild-kb", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir
    if args.source_file:
        xml_text = args.source_file.read_text(encoding="utf-8")
        source_label = str(args.source_file)
    else:
        xml_text = download_xml(args.url)
        source_label = args.url

    members = parse_members(xml_text)
    state_name_by_code, state_order = read_state_table(data_dir)
    names = senator_names(members)
    facts = senator_fact_lines(members, state_name_by_code, state_order)

    print(f"source: {source_label}")
    print(f"members: {len(members)}")
    print(f"states_with_facts: {len(facts)}")
    print("first_names:", ", ".join(names[:5]))
    print("first_facts:", " | ".join(facts[:3]))

    if not args.write:
        print("dry_run: pass --write to update local data files")
        return 0

    (data_dir / "senators.xml").write_text(xml_text, encoding="utf-8")
    (data_dir / "senators.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (data_dir / "senator_fact.txt").write_text("\n".join(facts) + "\n", encoding="utf-8")
    if not args.no_rebuild_kb:
        build_verified_senator_kb(data_dir, data_dir / "verified_senator_kb.jsonl")
    print("updated local senator data files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
