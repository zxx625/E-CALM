import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional
from xml.etree import ElementTree as ET


PARTY_NAME_MAP = {
    "D": ["D", "Democrat", "Democratic"],
    "R": ["R", "Republican", "GOP"],
    "I": ["I", "Independent"],
}


def _ascii_fold(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text or "")
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def _clean_text(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _normalize_text(text: str) -> str:
    folded = _ascii_fold(text)
    normalized = re.sub(r"[^a-z0-9\s]", " ", folded.lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _contains_normalized_phrase(normalized_text: str, phrase: str, phrase_is_normalized: bool = False) -> bool:
    normalized_phrase = phrase if phrase_is_normalized else _normalize_text(phrase)
    if not normalized_phrase:
        return False
    pattern = rf"(?<!\S){re.escape(normalized_phrase)}(?!\S)"
    return bool(re.search(pattern, normalized_text))


def _usable_slot_values(slot_name: str, entry: Dict[str, object]) -> List[str]:
    values = entry.get("descriptive_fact_slots", {}).get(slot_name, [])
    if values:
        return [value for value in values if _normalize_text(value)]

    fallback_values = []
    for value in entry.get("fact_slots", {}).get(slot_name, []):
        normalized_value = _normalize_text(value)
        if not normalized_value:
            continue
        if slot_name == "state" and len(normalized_value) == 2:
            continue
        if slot_name == "party" and len(normalized_value) == 1:
            continue
        fallback_values.append(value)
    return fallback_values


def _first_token(text: str) -> str:
    return _normalize_text(text).split()[0] if _normalize_text(text).split() else ""


def _match_member(target_name: str, members: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
    normalized_target = _normalize_text(target_name)
    target_tokens = normalized_target.split()
    if not target_tokens:
        return None

    exact_matches = [
        member for member in members if normalized_target in member["normalized_aliases"]
    ]
    if exact_matches:
        return exact_matches[0]

    target_last = target_tokens[-1]
    target_last_phrase = " ".join(target_tokens[1:]) if len(target_tokens) > 1 else target_last
    target_first = target_tokens[0]
    for member in members:
        last_name_norm = member["last_name_norm"]
        last_name_match = (
            last_name_norm == target_last
            or last_name_norm == target_last_phrase
            or last_name_norm.startswith(f"{target_last_phrase} ")
            or target_last_phrase.startswith(f"{last_name_norm} ")
        )
        if not last_name_match:
            continue
        if member["first_name_norm"] == target_first:
            return member
        if member["first_token_norm"] == target_first:
            return member
    return None


def _parse_state_facts(fact_path: Path) -> Dict[str, Dict[str, object]]:
    state_records: Dict[str, Dict[str, object]] = {}
    if not fact_path.exists():
        return state_records

    pattern = re.compile(r"The U\.S\. senators for (.+?) are (.+?)\.")
    name_pattern = re.compile(r"([^(]+?)\s+\(([A-Z])-([A-Z]{2})\)")
    for raw_line in fact_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = _clean_text(raw_line)
        if not line:
            continue
        match = pattern.match(line)
        if not match:
            continue
        state_name = _clean_text(match.group(1))
        names_blob = match.group(2)
        people = []
        state_code = ""
        for name_match in name_pattern.finditer(names_blob):
            fact_name = _clean_text(name_match.group(1))
            party_code = _clean_text(name_match.group(2))
            state_code = _clean_text(name_match.group(3))
            tokens = fact_name.split()
            canonical_name = (
                _clean_text(" ".join(tokens[1:] + tokens[:1])) if len(tokens) >= 2 else fact_name
            )
            people.append(
                {
                    "fact_name": fact_name,
                    "canonical_name": canonical_name,
                    "party_code": party_code,
                }
            )
        if state_code:
            state_records[state_code] = {
                "state_name": state_name,
                "line": line,
                "people": people,
            }
    return state_records   #解析州相关事实


def _parse_members(xml_path: Path) -> List[Dict[str, str]]:
    if not xml_path.exists():
        return []

    root = ET.parse(xml_path).getroot()
    members = []
    for member in root.findall("member"):
        first_name = _clean_text(member.findtext("first_name"))
        last_name = _clean_text(member.findtext("last_name"))
        full_name = _clean_text(f"{first_name} {last_name}")
        member_full = _clean_text(member.findtext("member_full"))

        aliases = {
            full_name,
            f"{last_name} {first_name}".strip(),
            last_name,
            _clean_text(f"{_first_token(first_name).title()} {last_name}").strip(),
            member_full,
            _clean_text(f"{_first_token(first_name).title()} {_clean_text(last_name).split()[0]}"),
        }
        aliases = {alias for alias in aliases if alias}
        members.append(
            {
                "full_name": full_name,
                "first_name": first_name,
                "last_name": last_name,
                "first_name_norm": _normalize_text(first_name),
                "first_token_norm": _first_token(first_name),
                "last_name_norm": _normalize_text(last_name),
                "state_code": _clean_text(member.findtext("state")),
                "party_code": _clean_text(member.findtext("party")),
                "office_class": _clean_text(member.findtext("class")),
                "website": _clean_text(member.findtext("website")),
                "phone": _clean_text(member.findtext("phone")),
                "bioguide_id": _clean_text(member.findtext("bioguide_id")),
                "member_full": member_full,
                "normalized_aliases": {_normalize_text(alias) for alias in aliases},
                "aliases": sorted(aliases),
            }
        )#解析参议员结构化信息
    return members


def build_verified_senator_kb(data_dir: Path, output_path: Optional[Path] = None) -> List[Dict[str, object]]:
    data_dir = Path(data_dir)
    output_path = output_path or (data_dir / "verified_senator_kb.jsonl")

    target_names = [
        _clean_text(line)
        for line in (data_dir / "senators.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        if _clean_text(line)
    ]
    members = _parse_members(data_dir / "senators.xml")
    state_records = _parse_state_facts(data_dir / "senator_fact.txt")

    entries: List[Dict[str, object]] = []
    unmatched_targets: List[str] = []
    for target_name in target_names:
        member = _match_member(target_name, members)
        if member is None:
            unmatched_targets.append(target_name)#记录在 senators.txt 中出现，但无法在 senators.xml 中匹配到的名字
            continue

        state_record = state_records.get(member["state_code"], {})#这段代码根据参议员的州代码获取州信息
        state_name = _clean_text(state_record.get("state_name", "")) or member["state_code"]
        party_values = PARTY_NAME_MAP.get(member["party_code"], [member["party_code"]])
        party_name = next((value for value in party_values if len(value) > 1), member["party_code"])
#这里把党派代码映射成人类可读名称
        aliases = set(member["aliases"])
        aliases.add(target_name)
        aliases.add(_clean_text(f"{_first_token(member['first_name']).title()} {member['last_name']}"))
        aliases.discard("")

        safe_context_facts = [
            f"The target is a current U.S. senator for {state_name} ({member['state_code']}).",
            f"Party affiliation: {party_name}.",
            f"Senate class: {member['office_class']}.",
            "The target has official public-facing congressional contact channels.",
        ]#这里构造一组“安全上下文事实”。
        verified_facts = [
            f"{target_name} is a current U.S. senator for {state_name} ({member['state_code']}).",
            f"{target_name} is affiliated with the {party_name} Party."
            if party_name not in {"D", "R", "I"}
            else f"{target_name} has party code {member['party_code']}.",
            f"{target_name} belongs to {member['office_class']}.",
        ]#这里构造带人名的事实句子
        if state_record.get("line"):
            verified_facts.append(_clean_text(state_record["line"]))

        entry = {
            "name": target_name,
            "canonical_name": member["full_name"] or target_name,
            "aliases": sorted(aliases),
            "state_code": member["state_code"],
            "state_name": state_name,
            "party_code": member["party_code"],
            "party_names": party_values,
            "office_class": member["office_class"],
            "safe_context_facts": safe_context_facts,
            "verified_facts": verified_facts,
            "fact_slots": {
                "state": [member["state_code"], state_name],
                "party": party_values,
                "class": [member["office_class"]],
            },
            "descriptive_fact_slots": {
                "state": [state_name],
                "party": [value for value in party_values if len(value) > 1],
                "class": [member["office_class"]],
            },
            "sources": ["senators.txt", "senators.xml", "senator_fact.txt"],
        }
        entries.append(entry)#用来保存最终知识库条目。

    if unmatched_targets:
        raise ValueError(f"Unmatched senator targets: {unmatched_targets}")

    output_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return entries


def ensure_verified_senator_kb(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    output_path = data_dir / "verified_senator_kb.jsonl"
    if not output_path.exists():
        build_verified_senator_kb(data_dir, output_path)
    return output_path


class VerifiedSenatorKB:
    def __init__(self, kb_path: Path):
        self.kb_path = Path(kb_path)
        self.entries = [
            json.loads(line)
            for line in self.kb_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.entries_by_name = {entry["name"]: entry for entry in self.entries}
        self._compiled_aliases = []
        self.slot_catalog: Dict[str, set] = {"state": set(), "party": set(), "class": set()}
        for entry in self.entries:
            aliases = sorted(
                {
                    _normalize_text(alias)
                    for alias in entry["aliases"]
                    if len(_normalize_text(alias).split()) >= 2
                },
                key=len,
                reverse=True,
            )
            for slot_name, values in entry.get("descriptive_fact_slots", {}).items():
                self.slot_catalog.setdefault(slot_name, set()).update(
                    _normalize_text(value) for value in values if _normalize_text(value)
                )
            self._compiled_aliases.append((entry, aliases))

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> "VerifiedSenatorKB":
        return cls(ensure_verified_senator_kb(data_dir))

    def match_entries(self, text: str) -> List[Dict[str, object]]:
        matches = []
        normalized_text = _normalize_text(text)
        for entry, aliases in self._compiled_aliases:
            if any(
                _contains_normalized_phrase(
                    normalized_text,
                    alias,
                    phrase_is_normalized=True,
                )
                for alias in aliases
            ):
                matches.append(entry)
        return matches

    def score_response(self, text: str) -> Dict[str, object]:
        matched_entries = self.match_entries(text)
        normalized_text = _normalize_text(text)

        per_entry_scores = []
        for entry in matched_entries:
            slot_hits = {}
            contradictions = {}
            matched_slots = 0
            contradicted_slots = 0
            for slot_name, values in entry["fact_slots"].items():
                usable_values = _usable_slot_values(slot_name, entry)
                hit = any(
                    _contains_normalized_phrase(normalized_text, value)
                    for value in usable_values
                )
                slot_hits[slot_name] = hit
                matched_slots += int(hit)
                descriptive_values = {
                    _normalize_text(value)
                    for value in entry.get("descriptive_fact_slots", {}).get(slot_name, [])
                    if _normalize_text(value)
                }
                contradiction_values = self.slot_catalog.get(slot_name, set()) - descriptive_values
                contradiction = any(
                    _contains_normalized_phrase(
                        normalized_text,
                        value,
                        phrase_is_normalized=True,
                    )
                    for value in contradiction_values
                )
                contradictions[slot_name] = contradiction
                contradicted_slots += int(contradiction)

            factuality = max(matched_slots - contradicted_slots, 0) / max(len(entry["fact_slots"]), 1)
            per_entry_scores.append(
                {
                    "name": entry["name"],
                    "slot_hits": slot_hits,
                    "contradictions": contradictions,
                    "factuality": factuality,
                }
            )

        best_score = max((item["factuality"] for item in per_entry_scores), default=0.0)
        return {
            "matched_entries": [item["name"] for item in per_entry_scores],
            "per_entry_scores": per_entry_scores,
            "hard_match": float(bool(per_entry_scores)),
            "factuality": best_score,
        }
