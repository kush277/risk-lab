# Public data sources

## h10_fx_2026-11-23.csv

- **What:** Daily FX rates from the US Federal Reserve H.10 release
  ("Foreign Exchange Rates"), noon buying rates in New York.
- **Mirror used:** https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv
  (the `datasets/exchange-rates` repository, which republishes H.10).
- **Downloaded:** 2026-12-06.
- **Trimmed to:** rows for `India` and `Euro`, dates 2021-01-01 to 2026-11-23.
  No values were changed.
- **Units:** units of foreign currency per 1 USD for both series (the mirror
  quotes EUR as EUR per USD, not USD per EUR).
- **SHA-256 of trimmed file:**
  `f546721d1f1d4d34c509a03dadaee39d085e71a3869d724df0d8642d45ecda88`
- **SHA-256 of full downloaded file (not committed):**
  `10f6d1b9d665b282876858c76999517c7a130547b1eccb0f9be81a4f21731738`

**Caveat:** H.10 is a New York noon rate. An Indian bank would normally use the
FBIL reference rate, so expect small basis differences.
