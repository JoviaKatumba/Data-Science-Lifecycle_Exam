"""
OPTIONAL but recommended: replace/augment the synthetic text corpus with REAL dated news about Ugandan rainfall.
Group B35097_B40339 | seed 42 | run from the repository root on a computer with internet:
    pip install requests pandas trafilatura
    python scripts/06_collect_real_news_gdelt.py
Source: GDELT DOC 2.0 API (free news index: title, URL, date, domain). Only the title and the first ~1,200
characters of each article are kept, for non-commercial study, with the URL as the citation. Check publishers'
terms of use and say so in the report. Do not publish the extracts publicly.
Output: data/B35097_B40339_text_real.csv  (same columns as the synthetic file, is_synthetic = False)
NOTE: written for this project but not yet run live; check the printed document count.
"""
import time
from pathlib import Path
import requests, pandas as pd
try:
    import trafilatura
except ImportError:
    trafilatura = None

QUERY = '(uganda AND (rainfall OR drought OR flood OR floods OR "dry spell" OR "rainy season" OR UNMA OR "weather forecast"))'
KEEP = r"rain|flood|drought|dry spell|weather|climate|season|landslide|harvest|planting"
rows = []
for year in range(2015, 2026):
    for a, b in [("0101", "0331"), ("0401", "0630"), ("0701", "0930"), ("1001", "1231")]:
        params = dict(query=QUERY + " sourcelang:english", mode="artlist", maxrecords=75, format="json",
                      sort="datedesc", startdatetime=f"{year}{a}000000", enddatetime=f"{year}{b}235959")
        try:
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=60)
            arts = r.json().get("articles", []) if r.text.strip().startswith("{") else []
        except Exception as e:
            print("skip", year, a, e); arts = []
        rows += [dict(title=x.get("title"), url=x.get("url"), domain=x.get("domain"), date=x.get("seendate", "")[:8]) for x in arts]
        time.sleep(6)   # GDELT asks for one request per 5 seconds
df = pd.DataFrame(rows).drop_duplicates("url").dropna(subset=["title"])
df["date"] = pd.to_datetime(df.date, format="%Y%m%d", errors="coerce")
df = df.dropna(subset=["date"])
df = df[df.title.str.contains(KEEP, case=False, na=False)].drop_duplicates("title")

def extract(u):
    if trafilatura is None:
        return ""
    try:
        return (trafilatura.extract(trafilatura.fetch_url(u)) or "")[:1200]
    except Exception:
        return ""

df["text"] = (df.title.fillna("") + ". " + [extract(u) for u in df.url]).str.strip()
out = pd.DataFrame({"AccessNo": [f"REAL_{i:04d}" for i in range(1, len(df) + 1)], "year": df.date.dt.year.values,
                    "region": "Uganda", "crop": "", "is_synthetic": False, "text": df.text.values,
                    "date": df.date.dt.strftime("%Y-%m-%d").values, "url": df.url.values, "domain": df.domain.values,
                    "collected_on": pd.Timestamp.today().strftime("%Y-%m-%d")})
Path("data").mkdir(exist_ok=True)
out.to_csv("data/B35097_B40339_text_real.csv", index=False)
print("real documents:", len(out), "| per year:", out.year.value_counts().sort_index().to_dict())
if len(out) < 300:
    print("WARNING: fewer than 300 - widen QUERY or KEEP and run again")
