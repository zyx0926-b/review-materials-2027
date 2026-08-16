# Stock Matching Rules

Stock matching is deterministic and does not use account source, future returns, or model labels. The matcher recognizes six-digit codes, exchange-prefixed or suffixed codes, current short names, full company names, historical names, and curated aliases. Ambiguous aliases are excluded. Very short or ordinary-language aliases require nearby securities context or an explicit stock marker.

Each match stores the stock code, element identifier, speaker role, source offsets, exact substring, method, and strength. Overlapping matches retain the longer and stronger candidate. A thread enters the market review branch only when the accepted matches identify one unique stock. This branch cannot change CORE or any B/S label.

The private dictionary is built from licensed security reference data. The release uses the public dictionary schema below without redistributing licensed rows:

```text
stock_code,alias,alias_type,current_short_name,is_ambiguous
```

Accepted `alias_type` values include `CURRENT_SHORT_NAME`, `COMPANY_FULL_NAME`, `HISTORICAL_SHORT_NAME`, `COMPANY_STEM`, and `FORMER_CODE`.
