#!/usr/bin/env python3
"""ML-1M -> Wikidata entity linking + genre/director KG construction.

Steps
  1. link   : normalize ML-1M titles, match on (title, year) against Wikidata films
  2. sample : write random links (per method) to CSV for manual precision check
  3. score  : read the annotated CSV (column `correct` = 1/0) and print precision
  4. build  : build (head, relation, tail) integer triples (genre, director, actor, country) + stats

Usage
  python ml1m_kg.py link   --ml ml-1m --out out
  python ml1m_kg.py sample --out out
  # fill the `correct` column (1/0) in out/link_sample.csv by hand
  python ml1m_kg.py score  --out out
  python ml1m_kg.py validate --out out --kb4rec ml2fb.txt   # cross-check vs KB4Rec
  python ml1m_kg.py build  --ml ml-1m --out out
  python ml1m_kg.py selftest
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import requests

from src.config import DATA_DIR

SPARQL = "https://query.wikidata.org/sparql"
UA = "ml1m-kg-linker/0.1 (research; contact: atamnamedslimane@gmail.com)"  # set a real contact
ARTICLES = [
    "the",
    "a",
    "an",
    "la",
    "le",
    "les",
    "l'",
    "il",
    "lo",
    "i",
    "gli",
    "das",
    "der",
    "die",
    "ein",
    "eine",
    "el",
    "los",
    "las",
    "un",
    "une",
    "de",
    "het",
    "den",
    "det",
    "os",
    "o",
    "as",
]

# With several candidates, the top one needs this many times the sitelinks of the second.
DOMINANCE = 3
# Year-index links below this are re-checked by the title pass.
MIN_SITELINKS = 5


# ----------------------------------------------------------------- normalization
def strip_accents(s):
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


def fix_article(t):
    """'Matrix, The' -> 'The Matrix'; "Etrange Noel, L'" -> "L'Etrange Noel"."""
    t = t.strip()
    m = re.match(
        r"^(.*),\s+(" + "|".join(re.escape(a) for a in ARTICLES if a != "l'") + r")$",
        t,
        re.I,
    )
    if m:
        return f"{m.group(2)} {m.group(1)}"
    m = re.match(r"^(.*),\s*(l')$", t, re.I)
    if m:
        return f"{m.group(2)}{m.group(1)}"
    return t


def norm(t):
    t = strip_accents(t).lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_ml_title(raw):
    """Return (year, [candidate normalized titles]). Handles 'Main, The (Alt, La) (1995)'."""
    raw = raw.strip()
    m = re.search(r"\((\d{4})\)\s*$", raw)
    year = int(m.group(1)) if m else None
    body = raw[: m.start()].strip() if m else raw
    # peel trailing parenthetical alternates: "Main (Alt1) (Alt2)"
    alts = []
    while True:
        m2 = re.search(r"\(([^()]*)\)\s*$", body)
        if not m2:
            break
        alts.append(m2.group(1).strip())
        body = body[: m2.start()].strip()
    cands = [norm(fix_article(body))]
    for a in alts:
        a = re.sub(r"^(a\.k\.a\.|aka)\s*", "", a, flags=re.I)
        cands.append(norm(fix_article(a)))
    # also the version with a trailing subtitle after ':' dropped
    cands += [norm(fix_article(body.split(":")[0]))] if ":" in body else []
    seen, out = set(), []
    for c in cands:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return year, out


def pick_candidate(pool):
    """pool: {qid: (label, sitelinks, year_offset)}. Returns (qid, value) for a single
    or clearly dominant candidate, else None (empty or ambiguous)."""
    if not pool:
        return None
    ranked = sorted(
        pool.items(),
        key=lambda kv: (-kv[1][1], 2 if kv[1][2] is None else abs(kv[1][2]), kv[0]),
    )
    if len(ranked) > 1 and ranked[0][1][1] < DOMINANCE * max(ranked[1][1][1], 1):
        return None
    return ranked[0]


# ----------------------------------------------------------------- wikidata
class QueryTimeout(Exception):
    """WDQS killed the query (60 s limit). Retrying the same query is pointless: split it."""


FILM_TYPES = "wd:Q11424 wd:Q202866 wd:Q93204 wd:Q24862 wd:Q24869 wd:Q226730 wd:Q157443"


def sparql(query, retries=6):
    """One un-paginated query. Honours Retry-After on 429, backs off on 5xx / network
    errors, fails fast on other 4xx (e.g. a SPARQL syntax error), and raises
    QueryTimeout when WDQS reports a query timeout."""
    for attempt in range(retries):
        try:
            r = requests.post(
                SPARQL,
                data={"query": query, "format": "json"},
                headers={"User-Agent": UA, "Accept": "application/sparql-results+json"},
                timeout=90,
            )
        except requests.Timeout as e:
            raise QueryTimeout(str(e)) from e
        except requests.RequestException as e:
            wait = min(10 * 2**attempt, 120)
            print(f"  network error ({type(e).__name__}); retry in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 200:
            try:
                return r.json()["results"]["bindings"]
            except (ValueError, KeyError):
                pass  # truncated or HTML body: fall through and retry
        elif r.status_code == 429:
            ra = r.headers.get("Retry-After", "")
            wait = int(ra) if ra.isdigit() else min(30 * 2**attempt, 300)
            print(f"  429 rate limited; waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        elif r.status_code == 500 and "timeout" in r.text.lower():
            raise QueryTimeout(r.text[:200])
        elif 400 <= r.status_code < 500:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        wait = min(10 * 2**attempt, 120)
        print(f"  HTTP {r.status_code}; retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError("Wikidata query kept failing after retries")


def films_in_range(d0, d1, langs):
    """Raw bindings for films released in [d0, d1) (ISO dates). If WDQS times out the
    range is halved and the halves are queried separately, so no pagination is needed.
    """
    lg = ", ".join(f"'{l}'" for l in langs)
    q = f"""
SELECT ?f ?label ?sl WHERE {{
  ?f wdt:P31 ?t ; wdt:P577 ?d .
  VALUES ?t {{ {FILM_TYPES} }}
  FILTER(?d >= "{d0}T00:00:00Z"^^xsd:dateTime && ?d < "{d1}T00:00:00Z"^^xsd:dateTime)
  ?f wikibase:sitelinks ?sl .
  {{ ?f rdfs:label ?label FILTER(LANG(?label) IN ({lg})) }}
  UNION {{ ?f skos:altLabel ?label FILTER(LANG(?label) IN ({lg})) }}
}}"""
    try:
        return sparql(q)
    except QueryTimeout:
        a, b = date.fromisoformat(d0), date.fromisoformat(d1)
        if (b - a).days <= 1:
            raise
        m = (a + (b - a) // 2).isoformat()
        print(f"  timeout on {d0}..{d1}; splitting at {m}", flush=True)
        return films_in_range(d0, m, langs) + films_in_range(m, d1, langs)


def films_for_year(y, langs, cache_dir):
    """[[qid, label, sitelinks], ...] for one release year, cached on disk."""
    path = os.path.join(cache_dir, f"{y}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    rows = films_in_range(f"{y}-01-01", f"{y + 1}-01-01", langs)
    out = [
        [b["f"]["value"].rsplit("/", 1)[1], b["label"]["value"], int(b["sl"]["value"])]
        for b in rows
    ]
    with open(path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def people(qids, prop, batch):
    """{film_qid: [[person_qid, name], ...]} for one property."""
    out = defaultdict(list)
    for i in range(0, len(qids), batch):
        vals = " ".join(f"wd:{q}" for q in qids[i : i + batch])
        # label is OPTIONAL and accepts `mul`: person names identical across languages
        # often have no `en` label, and a required label would silently drop the edge
        q = (
            f"SELECT ?f ?p ?name WHERE {{ VALUES ?f {{ {vals} }} ?f wdt:{prop} ?p . "
            f"OPTIONAL {{ ?p rdfs:label ?name FILTER(LANG(?name) IN ('en','mul')) }} }}"
        )
        for b in sparql(q):
            out[b["f"]["value"].rsplit("/", 1)[1]].append(
                [b["p"]["value"].rsplit("/", 1)[1], b.get("name", {}).get("value", "")]
            )
        time.sleep(1)
    return dict(out)


def directors(qids):
    return people(qids, "P57", 200)


def cast_members(qids):
    return people(qids, "P161", 100)


def countries(qids):
    return people(qids, "P495", 200)  # country of origin


def cached_relation(path, qids, fetch):
    """{qid: [[id, name], ...]} for all `qids`; only QIDs missing from the JSON cache
    at `path` are fetched, so changed links never lose their edges."""
    cache = json.load(open(path)) if os.path.exists(path) else {}
    missing = sorted(set(qids) - cache.keys())
    if missing:
        print(
            f"  fetching {os.path.basename(path)} for {len(missing)} films", flush=True
        )
        found = fetch(missing)
        cache.update({q: found.get(q, []) for q in missing})
        with open(path + ".tmp", "w") as f:
            json.dump(cache, f)
        os.replace(path + ".tmp", path)
    return cache


# ----------------------------------------------------------------- IO
def read_movies(ml):
    rows = []
    with open(os.path.join(ml, "movies.dat"), encoding="latin-1") as f:
        for line in f:
            mid, title, genres = line.rstrip("\n").split("::")
            rows.append((int(mid), title, genres.split("|")))
    return rows


def rating_counts(ml):
    """Counter movie_id -> #ratings from ratings.dat, or None if the file is absent.
    ML-1M movies.dat has 3,883 entries but only 3,706 have ratings."""
    rp = os.path.join(ml, "ratings.dat")
    if not os.path.exists(rp):
        return None
    cnt = Counter()
    with open(rp, encoding="latin-1") as f:
        for line in f:
            cnt[int(line.split("::")[1])] += 1
    return cnt


# ----------------------------------------------------------------- title fallback pass
TITLE_BATCH = 80


def raw_title_variants(raw):
    """Exact-case English label strings worth trying for one ML-1M title."""
    raw = raw.strip()
    m = re.search(r"\((\d{4})\)\s*$", raw)
    body = raw[: m.start()].strip() if m else raw
    alts = []
    while True:
        m2 = re.search(r"\(([^()]*)\)\s*$", body)
        if not m2:
            break
        alts.append(m2.group(1).strip())
        body = body[: m2.start()].strip()
    main = fix_article(body)
    strings = [main] + [
        fix_article(re.sub(r"^(a\.k\.a\.|aka)\s*", "", x, flags=re.I)) for x in alts
    ]
    extras = []  # subtitle fragments: weaker evidence, so only if long enough
    if ":" in main:
        extras += [main.split(":", 1)[1].strip(), main.split(":")[0].strip()]
    if " - " in main:
        extras.append(main.split(" - ")[-1].strip())
    strings += [x for x in extras if len(x) >= 6]
    out = []
    for s in strings:
        for v in (s, re.sub(r"\s+", " ", s.replace(":", "")).strip()):
            for w in (v, v.replace("'", "’")):  # straight and curly apostrophe
                if w and w not in out:
                    out.append(w)
    return out


def titles_batch(labels):
    """Raw bindings for exact English-label matches among films (any film subclass,
    any release-date statement). Halves the batch if WDQS times out."""
    esc = lambda l: l.replace("\\", "\\\\").replace('"', '\\"')
    # Labels identical across languages (most famous film titles: "Toy Story",
    # "The Matrix") are stored under the language code `mul`, with no `en` label.
    vals = " ".join(f'"{esc(l)}"@{lg}' for l in labels for lg in ("en", "mul"))
    q = f"""
SELECT ?f ?label ?sl ?d WHERE {{
  VALUES ?label {{ {vals} }}
  ?f rdfs:label ?label .
  ?f wdt:P31/wdt:P279* wd:Q11424 .
  ?f wikibase:sitelinks ?sl .
  OPTIONAL {{ ?f p:P577/ps:P577 ?d }}
}}"""
    try:
        return sparql(q)
    except QueryTimeout:
        if len(labels) == 1:
            print(f"  skipping {labels[0]!r}: query timed out", flush=True)
            return []
        h = len(labels) // 2
        return titles_batch(labels[:h]) + titles_batch(labels[h:])


def title_pass(a, movies, parsed, links, unresolved):
    """Second chance for movies the year index missed, and a re-check of weak links
    (few sitelinks). Updates `links` and `unresolved` in place."""
    todo_movies = [
        (mid, t)
        for mid, t, _ in movies
        if parsed[mid][0]
        and mid not in unresolved
        and (mid not in links or links[mid]["sitelinks"] < MIN_SITELINKS)
    ]
    variants = {mid: raw_title_variants(t) for mid, t in todo_movies}
    labels = sorted({s for v in variants.values() for s in v})
    path = os.path.join(a.out, "title_pass.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = [l for l in labels if l not in cache]
    print(
        f"title pass: {len(todo_movies)} unmatched or weak movies, {len(labels)} labels "
        f"({len(todo)} not cached)",
        flush=True,
    )
    for i in range(0, len(todo), TITLE_BATCH):
        batch = todo[i : i + TITLE_BATCH]
        acc = defaultdict(dict)  # label -> qid -> [sitelinks, set(years)]
        for b in titles_batch(batch):
            lab = b["label"]["value"]
            qid = b["f"]["value"].rsplit("/", 1)[1]
            ent = acc[lab].setdefault(qid, [int(b["sl"]["value"]), set()])
            d = b.get("d", {}).get("value", "")
            if re.match(r"^\d{4}-", d):
                ent[1].add(int(d[:4]))
        for l in batch:
            cache[l] = [[q, v[0], sorted(v[1])] for q, v in acc.get(l, {}).items()]
        with open(path + ".tmp", "w") as f:
            json.dump(cache, f)
        os.replace(path + ".tmp", path)
        print(
            f"  title batch {i // TITLE_BATCH + 1}/{-(-len(todo) // TITLE_BATCH)} done",
            flush=True,
        )
    added, replaced = 0, 0
    for mid, title in todo_movies:
        y, _ = parsed[mid]
        pool = {}  # qid -> (label, sitelinks, year offset or None)
        for s in variants[mid]:
            for qid, sl, years in cache.get(s, []):
                if years:
                    offs = [yy - y for yy in years if abs(yy - y) <= 1]
                    if not offs:
                        continue
                    off = min(offs, key=abs)
                else:
                    off = None
                prev = pool.get(qid)
                if prev is None or (
                    off is not None and (prev[2] is None or abs(off) < abs(prev[2]))
                ):
                    pool[qid] = (s, sl, off)
        dated = {q: v for q, v in pool.items() if v[2] is not None}
        usable = dated or pool  # undated items only if nothing is dated
        best = pick_candidate(usable)
        old = links.get(mid)
        if old is None:
            # an undated item is accepted only if it is the sole candidate
            if best is None or (not dated and len(usable) > 1):
                if len(usable) > 1:
                    unresolved.add(mid)
                continue
            added += 1
        else:  # weak link: replace only with a dated and better-known item
            if not dated or best is None:
                if any(v[1] > old["sitelinks"] for v in dated.values()):
                    del links[mid]  # better candidates exist but none is clear
                    unresolved.add(mid)
                continue
            if best[0] == old["qid"] or best[1][1] <= old["sitelinks"]:
                continue
            replaced += 1
        q, (lab, sl, off) = best
        links[mid] = {
            "qid": q,
            "label": lab,
            "year_offset": off,
            "n_candidates": len(usable),
            "sitelinks": sl,
            "ml_title": title,
            "via": "title_pass",
        }
    print(f"title pass linked {added} more, replaced {replaced} weak links", flush=True)


def cmd_diagnose(a):
    """Why is a title missing from the year index? Prints types and release dates (with ranks)."""
    if not a.title:
        sys.exit("--title is required, e.g. --title 'The Matrix'")
    t = a.title.replace("\\", "\\\\").replace('"', '\\"')
    q = f"""
SELECT ?f ?lab ?t ?tr ?d ?dr ?sl WHERE {{
  VALUES ?lab {{ "{t}"@en "{t}"@mul }}
  ?f rdfs:label ?lab ; wikibase:sitelinks ?sl .
  OPTIONAL {{ ?f p:P31 ?ts . ?ts ps:P31 ?t ; wikibase:rank ?tr . }}
  OPTIONAL {{ ?f p:P577 ?dst . ?dst ps:P577 ?d ; wikibase:rank ?dr . }}
}}"""
    rank = lambda b, k: b[k]["value"].rsplit("#", 1)[-1].replace("Rank", "")
    items = defaultdict(
        lambda: {"sl": 0, "types": set(), "dates": set(), "lang": set()}
    )
    for b in sparql(q):
        it = items[b["f"]["value"].rsplit("/", 1)[1]]
        it["sl"] = int(b["sl"]["value"])
        it["lang"].add(b.get("lab", {}).get("xml:lang", "?"))
        if "t" in b:
            it["types"].add((b["t"]["value"].rsplit("/", 1)[1], rank(b, "tr")))
        if "d" in b:
            it["dates"].add((b["d"]["value"][:10], rank(b, "dr")))
    if not items:
        print(f"no item with English label {a.title!r}")
    for qid, it in sorted(items.items(), key=lambda kv: -kv[1]["sl"])[:8]:
        print(f"{qid}  sitelinks={it['sl']}  label language: {sorted(it['lang'])}")
        print("   P31 :", sorted(it["types"]) or "none")
        print("   P577:", sorted(it["dates"]) or "none")
    print(
        "(year query accepts P31 in: Q11424 film, Q202866 animated film, Q93204 documentary, "
        "Q24862 short, Q24869 feature, Q226730 silent, Q157443 comedy; and only best-rank P577)"
    )


# ----------------------------------------------------------------- link
def cmd_link(a):
    os.makedirs(a.out, exist_ok=True)
    movies = read_movies(DATA_DIR)
    parsed = {mid: parse_ml_title(t) for mid, t, _ in movies}
    years = sorted({y for y, _ in parsed.values() if y})
    index = defaultdict(dict)  # (norm_title, year) -> {qid: (label, sitelinks)}

    langs = [l.strip() for l in a.langs.split(",") if l.strip()]
    langs = tuple(dict.fromkeys(langs + ["mul"]))  # `mul` is always indexed
    cache_dir = os.path.join(a.out, "cache_" + "-".join(langs))
    os.makedirs(cache_dir, exist_ok=True)
    query_years = sorted({y + offset for y in years for offset in (-1, 0, 1)})
    t0, done = time.time(), 0
    ex = ThreadPoolExecutor(max_workers=a.workers)
    futs = {ex.submit(films_for_year, y, langs, cache_dir): y for y in query_years}
    try:
        for fut in as_completed(futs):
            y = futs[fut]
            for qid, label, sl in fut.result():
                index[(norm(label), y)][qid] = (label, sl)
            done += 1
            print(
                f"[{done}/{len(query_years)}] year {y} done, "
                f"{int(time.time() - t0)}s elapsed, index size {len(index)}",
                flush=True,
            )
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        print(
            "stopped; finished years are cached: rerun the same command to resume",
            flush=True,
        )
        raise
    ex.shutdown()

    links, unresolved = {}, set()
    for mid, title, _ in movies:
        y, cands = parsed[mid]
        if not y:
            continue
        pool = {}  # qid -> (label, sitelinks, year offset)
        for dy in (0, -1, 1):  # all three years; exact offset wins per qid
            for c in cands:
                for qid, (label, sl) in index.get((c, y + dy), {}).items():
                    pool.setdefault(qid, (label, sl, dy))
        if not pool:
            continue
        best = pick_candidate(pool)
        if best is None:
            unresolved.add(mid)
            continue
        qid, (label, sl, dy) = best
        links[mid] = {
            "qid": qid,
            "label": label,
            "year_offset": dy,
            "n_candidates": len(pool),
            "sitelinks": sl,
            "ml_title": title,
            "via": "year_index",
        }

    if not a.no_title_pass:
        title_pass(a, movies, parsed, links, unresolved)

    ov_path = os.path.join(a.out, "overrides.json")
    if os.path.exists(ov_path):
        titles = {mid: t for mid, t, _ in movies}
        for mid, qid in json.load(open(ov_path)).items():
            mid = int(mid)  # keys are ints in memory, strings only after dump
            links[mid] = {
                "qid": qid,
                "label": titles[mid],
                "year_offset": 0,
                "n_candidates": 1,
                "sitelinks": None,
                "ml_title": titles[mid],
                "via": "manual",
            }
    for v in links.values():
        v["low_confidence"] = v["via"] != "manual" and v["sitelinks"] < MIN_SITELINKS
    with open(os.path.join(a.out, "links.json"), "w") as f:
        json.dump(links, f, indent=1)

    cnt = rating_counts(DATA_DIR) or Counter()
    by_title = defaultdict(set)  # normalized title -> years it exists in the index
    for t, yy in index:
        by_title[t].add(yy)
    reasons = Counter()
    miss = []
    for mid, title, _ in movies:
        if mid in links:
            continue
        y, cands = parsed[mid]
        other = sorted({yy for c in cands for yy in by_title.get(c, ())})
        if not y:
            reason = "no_year"
        elif mid in unresolved:
            reason = "ambiguous"
        elif other:
            reason = "title_in_other_year"
        else:
            reason = "title_not_in_index"
        reasons[reason] += 1
        miss.append(
            [
                mid,
                title,
                y,
                cnt.get(mid, 0),
                reason,
                " ".join(map(str, other)),
                " | ".join(cands),
            ]
        )
    miss.sort(key=lambda r: -r[3])  # most-rated first: the misses that matter most
    with open(os.path.join(a.out, "unmatched.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ml_id",
                "ml_title",
                "ml_year",
                "n_ratings",
                "reason",
                "title_found_in_years",
                "candidates",
            ]
        )
        w.writerows(miss)

    n = len(movies)
    via = Counter(v["via"] for v in links.values())
    print(
        f"linked {len(links)}/{n} = {100*len(links)/max(n,1):.1f}%  (all movies.dat entries; "
        f"by method {dict(via)})   "
        f"(exact-year {sum(v['year_offset']==0 for v in links.values())}, "
        f"low confidence {sum(v['low_confidence'] for v in links.values())})"
    )
    if cnt:
        rl = sum(1 for m_ in links if m_ in cnt)
        print(
            f"rated subset (the 3,706): linked {rl}/{len(cnt)} = {100*rl/len(cnt):.1f}%"
        )
    print(
        f"unmatched by reason: {dict(reasons)}  -> {a.out}/unmatched.csv (most-rated first)"
    )


def cmd_sample(a):
    links = json.load(open(os.path.join(a.out, "links.json")))
    # Stratified by how the link was made: title_pass links are a small share of all
    # links but weaker evidence, so a plain random 50 would hold too few to say
    # anything about them. `score` re-weights by group size.
    per = getattr(a, "per_group", 25)
    groups = defaultdict(list)
    for mid in sorted(links):
        groups[links[mid].get("via", "")].append(mid)
    random.seed(a.seed)
    pick = []
    for g in sorted(groups):
        pick += random.sample(groups[g], min(per, len(groups[g])))
    random.shuffle(pick)
    path = os.path.join(a.out, "link_sample.csv")
    if os.path.exists(path):  # never destroy earlier annotations
        os.replace(path, f"{path}.{int(time.time())}.bak")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ml_id",
                "ml_title",
                "wikidata_label",
                "qid",
                "url",
                "year_offset",
                "n_candidates",
                "via",
                "correct",
            ]
        )
        for mid in pick:
            v = links[mid]
            w.writerow(
                [
                    mid,
                    v["ml_title"],
                    v["label"],
                    v["qid"],
                    f"https://www.wikidata.org/wiki/{v['qid']}",
                    v["year_offset"],
                    v["n_candidates"],
                    v.get("via", ""),
                    "",
                ]
            )
    print("wrote link_sample.csv; fill `correct` with 1/0, then run `score`")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials, in percent."""
    if n == 0:
        return 0.0, 100.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * (c - h), 100 * (c + h)


def cmd_score(a):
    rows = list(csv.DictReader(open(os.path.join(a.out, "link_sample.csv"))))
    done = [r for r in rows if r["correct"] in ("0", "1")]
    links = json.load(open(os.path.join(a.out, "links.json")))
    pop = Counter(v.get("via", "") for v in links.values())
    ok = sum(r["correct"] == "1" for r in done)
    print(
        f"{len(done)}/{len(rows)} sampled links inspected; pooled {ok}/{len(done)} correct "
        "(pooled is NOT representative: groups are deliberately oversampled)"
    )
    est, covered = 0.0, 0
    for g in sorted({r.get("via", "") for r in done}):
        sub = [r for r in done if r.get("via", "") == g]
        k = sum(r["correct"] == "1" for r in sub)
        lo, hi = wilson(k, len(sub))
        print(
            f"  via {g or '?'}: {k}/{len(sub)} = {100*k/len(sub):.1f}%  "
            f"(95% CI {lo:.0f}-{hi:.0f}%; {pop[g]} links in group)"
        )
        est += pop[g] * k / len(sub)
        covered += pop[g]
    if covered:
        print(
            f"estimated precision over all {covered} links (weighted by group size): "
            f"{100*est/covered:.1f}%"
        )


# ----------------------------------------------------------------- cross-check vs KB4Rec
def cmd_validate(a):
    """Compare OUR links with KB4Rec's ml2fb.txt (Freebase mids) via Wikidata P646.
    KB4Rec is used only as an independent check, never as the source of links."""
    links = json.load(open(os.path.join(a.out, "links.json")))
    kb = {}
    for line in open(a.kb4rec, encoding="utf-8", errors="replace"):
        p = line.split()
        if len(p) == 2 and p[0].isdigit():
            kb[p[0]] = p[1]
    qids = sorted({v["qid"] for v in links.values()})
    fb = defaultdict(set)
    for i in range(0, len(qids), 200):
        vals = " ".join(f"wd:{q}" for q in qids[i : i + 200])
        for b in sparql(
            f"SELECT ?f ?m WHERE {{ VALUES ?f {{ {vals} }} ?f wdt:P646 ?m }}"
        ):
            fb[b["f"]["value"].rsplit("/", 1)[1]].add(
                b["m"]["value"].replace("/m/", "m.", 1)
            )
    agree, disagree, no_kb, no_p646, bad = 0, 0, 0, 0, []
    for mid, v in links.items():
        if mid not in kb:
            no_kb += 1
            continue
        if v["qid"] not in fb:
            no_p646 += 1
            continue
        if kb[mid] in fb[v["qid"]]:
            agree += 1
        else:
            disagree += 1
            bad.append(
                (
                    mid,
                    v["ml_title"],
                    v["label"],
                    v["qid"],
                    kb[mid],
                    v["year_offset"],
                    v["n_candidates"],
                )
            )
    comp = agree + disagree
    print(
        f"our links: {len(links)}   not in KB4Rec: {no_kb}   Wikidata item has no Freebase ID: {no_p646}"
    )
    print(
        f"comparable: {comp}   agree: {agree}   disagree: {disagree}   agreement = {100*agree/max(comp,1):.1f}%"
    )
    with open(os.path.join(a.out, "link_disagreements.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ml_id",
                "ml_title",
                "our_label",
                "our_qid",
                "kb4rec_mid",
                "year_offset",
                "n_candidates",
            ]
        )
        w.writerows(bad)
    print(
        "disagreements -> link_disagreements.csv (review these first: either side may be wrong)"
    )


# ----------------------------------------------------------------- build KG
def cmd_build(a):
    movies = read_movies(DATA_DIR)
    cnt = rating_counts(DATA_DIR) or Counter()
    if cnt:  # KG over the 3,706 rated movies, not all 3,883 catalogue entries
        movies = [m_ for m_ in movies if m_[0] in cnt]
    links = json.load(open(os.path.join(a.out, "links.json")))
    qids = sorted({links[str(mid)]["qid"] for mid, _, _ in movies if str(mid) in links})
    dirs = cached_relation(os.path.join(a.out, "directors.json"), qids, directors)
    cast = cached_relation(os.path.join(a.out, "cast.json"), qids, cast_members)
    ctry = cached_relation(os.path.join(a.out, "countries.json"), qids, countries)

    # actors: keep only those appearing in >= min_actor_films of OUR films (an actor
    # linked to a single movie adds a leaf node and no collaborative signal), then at
    # most max_actors per film, most-connected actors first
    films_of = Counter()
    for q in qids:
        for aq in {x[0] for x in cast.get(q, [])}:
            films_of[aq] += 1
    keep = {aq for aq, c in films_of.items() if c >= a.min_actor_films}

    def film_actors(q):
        acts = sorted(
            {x[0] for x in cast.get(q, [])} & keep, key=lambda x: (-films_of[x], x)
        )
        return acts[: a.max_actors] if a.max_actors else acts

    ent = {}
    rel = {"genre": 0, "director": 1, "actor": 2, "country": 3}

    def eid(key):
        return ent.setdefault(key, len(ent))

    triples = set()
    for mid, _, _ in movies:  # movies first so ids are contiguous
        eid(("movie", mid))
    for mid, _, genres in movies:
        h = eid(("movie", mid))
        for g in genres:
            triples.add((h, rel["genre"], eid(("genre", g))))
        if str(mid) not in links:
            continue
        q = links[str(mid)]["qid"]
        for dq, _ in dirs.get(q, []):
            triples.add((h, rel["director"], eid(("person", dq))))
        for aq in film_actors(q):  # same ("person", qid) node as directors
            triples.add((h, rel["actor"], eid(("person", aq))))
        for cq, _ in ctry.get(q, []):
            triples.add((h, rel["country"], eid(("country", cq))))
    triples = sorted(triples)
    with open(os.path.join(a.out, "kg_triples.tsv"), "w") as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")
    with open(os.path.join(a.out, "entity2id.json"), "w") as f:
        json.dump({"|".join(map(str, k)): v for k, v in ent.items()}, f)
    with open(os.path.join(a.out, "relation2id.json"), "w") as f:
        json.dump(rel, f)
    # human-readable names for inspection / error analysis
    names = {}
    for src in (dirs, cast, ctry):
        for lst in src.values():
            for k, nm in lst:
                if nm:
                    names[k] = nm
    with open(os.path.join(a.out, "entity_names.tsv"), "w") as f:
        for (kind, key), v in ent.items():
            f.write(
                f"{v}\t{kind}\t{key}\t{names.get(key, '') if kind != 'movie' else ''}\n"
            )

    # statistics (graph treated as undirected for degree)
    deg = Counter()
    for h, _, t in triples:
        deg[h] += 1
        deg[t] += 1
    nm = len(movies)
    mdeg = {mid: deg[ent[("movie", mid)]] for mid, _, _ in movies}
    order = sorted(mdeg, key=lambda m: -cnt[m])
    head, tail = (
        order[: int(0.2 * nm)],
        order[int(0.2 * nm) :],
    )  # long tail = bottom 80%
    avg = lambda xs: sum(xs) / max(len(xs), 1)
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    kinds = Counter(k[0] for k in ent)
    print(
        f"entities {len(ent)} (movies {nm}, genres {kinds['genre']}, "
        f"persons {kinds['person']}, countries {kinds['country']})"
    )
    print(f"relations {len(rel)}   triples {len(triples)}")
    rc = Counter(r for _, r, _ in triples)
    for name, r in rel.items():
        cov = len({h for h, rr, _ in triples if rr == r})
        print(
            f"  {name:9s}: {rc[r]:6d} triples, {cov}/{nm} movies = {100*cov/max(nm,1):.1f}%"
        )
    print(f"average degree (all entities) {2*len(triples)/max(len(ent),1):.2f}")
    print(f"movie degree: mean {avg(list(mdeg.values())):.2f}")
    print(
        f"  head 20% popular : mean {avg([mdeg[m] for m in head]):.2f}, median {med([mdeg[m] for m in head])}"
    )
    print(
        f"  long tail (80%)  : mean {avg([mdeg[m] for m in tail]):.2f}, median {med([mdeg[m] for m in tail])}"
    )


# ----------------------------------------------------------------- selftest
def cmd_selftest(_):
    cases = {
        "Matrix, The (1999)": (1999, ["the matrix"]),
        "Toy Story (1995)": (1995, ["toy story"]),
        "City of Lost Children, The (Cité des enfants perdus, La) (1995)": (
            1995,
            ["the city of lost children", "la cite des enfants perdus"],
        ),
        "American President, The (1995)": (1995, ["the american president"]),
        "Shall We Dance? (1937)": (1937, ["shall we dance"]),
        "Etrange Noel de Monsieur Jack, L' (1993)": (
            1993,
            ["l etrange noel de monsieur jack"],
        ),
        "Star Wars: Episode IV - A New Hope (1977)": (
            1977,
            ["star wars episode iv a new hope", "star wars"],
        ),
        "Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963)": (
            1963,
            [
                "dr strangelove or how i learned to stop worrying and love the bomb",
                "dr strangelove or",
            ],
        ),
        "Rock, The (1996)": (1996, ["the rock"]),
        "Fast & Furious (1999)": (1999, ["fast and furious"]),
    }
    bad = 0
    for raw, (y, cands) in cases.items():
        gy, gc = parse_ml_title(raw)
        ok = gy == y and gc[: len(cands)] == cands
        bad += not ok
        print("OK  " if ok else "FAIL", raw, "->", gy, gc)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd",
        choices=[
            "link",
            "sample",
            "score",
            "validate",
            "build",
            "diagnose",
            "selftest",
        ],
    )
    p.add_argument("--out", default="out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--workers",
        type=int,
        default=2,
        help="parallel Wikidata queries (WDQS allows ~5; more mostly triggers 429s)",
    )
    p.add_argument(
        "--langs",
        default="en",
        help="label languages to index, e.g. en,fr,de (mul is always added)",
    )
    p.add_argument("--title", default=None, help="diagnose: English label to inspect")
    p.add_argument(
        "--no-title-pass",
        action="store_true",
        help="link: skip the title-based fallback",
    )
    p.add_argument(
        "--min-actor-films",
        type=int,
        default=2,
        help="build: keep actors appearing in at least this many ML films (1 = all)",
    )
    p.add_argument(
        "--max-actors",
        type=int,
        default=10,
        help="build: max actor edges per film, most-connected first (0 = unlimited)",
    )
    p.add_argument(
        "--kb4rec",
        default="ml2fb.txt",
        help="path to KB4Rec Linkage/ml2fb.txt (validate only)",
    )
    a = p.parse_args()

    a.out = Path(a.out)
    if not a.out.is_absolute():
        a.out = DATA_DIR / a.out

    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "link":
        cmd_link(a)

    elif a.cmd == "sample":
        cmd_sample(a)

    elif a.cmd == "score":
        cmd_score(a)

    elif a.cmd == "validate":
        cmd_validate(a)

    elif a.cmd == "build":
        cmd_build(a)

    elif a.cmd == "diagnose":
        cmd_diagnose(a)

    elif a.cmd == "selftest":
        cmd_selftest(a)
