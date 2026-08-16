from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


CODE_PATTERN = re.compile(r"(?<![0-9A-Za-z])(?:(SH|SZ|BJ)\s*)?(\d{6})(?:\s*[.]\s*(SH|SZ|BJ))?(?!\d)", re.I)
SECURITY_CONTEXT = re.compile(r"股票|个股|标的|股份|证券|A股|买入|卖出|持仓|涨停|跌停|股价|开盘|收盘|仓位")


@dataclass(frozen=True)
class Alias:
    stock_code: str
    text: str
    alias_type: str


def load_aliases(path: Path) -> tuple[set[str], list[Alias]]:
    codes, aliases = set(), []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            code = str(row["stock_code"]).zfill(6)
            codes.add(code)
            if str(row.get("is_ambiguous", "0")) == "1":
                continue
            text = str(row.get("alias", "")).strip()
            if text:
                aliases.append(Alias(code, text, str(row.get("alias_type", "ALIAS"))))
    return codes, sorted(aliases, key=lambda item: len(item.text), reverse=True)


def match_text(text: str, codes: set[str], aliases: list[Alias]) -> list[dict]:
    candidates = []
    for match in CODE_PATTERN.finditer(text):
        code = match.group(2)
        if code in codes:
            candidates.append({"stock_code": code, "char_start": match.start(), "char_end": match.end(), "matched_text": match.group(0), "method": "EXPLICIT_CODE"})
    for alias in aliases:
        start = 0
        while True:
            start = text.find(alias.text, start)
            if start < 0:
                break
            end = start + len(alias.text)
            nearby = text[max(0, start - 10):min(len(text), end + 10)]
            explicit = any(marker in text[max(0, start - 2):min(len(text), end + 2)] for marker in ("$", "＄", "#"))
            if len(alias.text) > 2 or explicit or SECURITY_CONTEXT.search(nearby):
                candidates.append({"stock_code": alias.stock_code, "char_start": start, "char_end": end, "matched_text": text[start:end], "method": alias.alias_type})
            start = end
    accepted = []
    for item in sorted(candidates, key=lambda row: (row["char_start"], -(row["char_end"] - row["char_start"]))):
        if any(not (item["char_end"] <= prior["char_start"] or item["char_start"] >= prior["char_end"]) for prior in accepted):
            continue
        accepted.append(item)
    return accepted


def unique_stock(matches: list[dict]) -> str | None:
    codes = sorted({item["stock_code"] for item in matches})
    return codes[0] if len(codes) == 1 else None
