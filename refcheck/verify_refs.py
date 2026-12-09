"""Resolve every DOI in references.bib through Crossref (DataCite for 10.48550) and compare title, first author and year."""
import re, sys, json, time, urllib.request, urllib.parse

def field(body, name):
    m = re.search(r'\b' + name + r'\s*=\s*[{"](.*?)[}"],?\s*\n', body + "\n", re.S)
    return m.group(1).strip() if m else ""

def norm(s):
    s = re.sub(r"\\[a-zA-Z]+|\\.|[{}$]", "", s.lower())
    return re.sub(r"[^a-z0-9]", "", s)

def get(url):
    last = None
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0 (mailto:none@example.org)"})
            return json.load(urllib.request.urlopen(req, timeout=40))
        except Exception as e:
            last = e
            time.sleep(2 + 3 * k)
    raise last

def main(path, out):
    txt = open(path).read()
    entries = re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S)
    rows = []
    for typ, key, body in entries:
        doi = field(body, "doi"); title = field(body, "title"); year = field(body, "year")
        author = field(body, "author").split(" and ")[0].split(",")[0]
        r = {"key": key, "doi": doi, "bib_title": title, "bib_year": year, "bib_first_author": author}
        try:
            if doi.startswith("10.48550"):
                d = get("https://api.datacite.org/dois/" + urllib.parse.quote(doi))["data"]["attributes"]
                t = d["titles"][0]["title"]; au = d["creators"][0].get("familyName", d["creators"][0]["name"].split(",")[0]); yr = str(d.get("publicationYear"))
                r["registry"] = "DataCite"
            else:
                d = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
                t = (d.get("title") or [""])[0]; au = (d.get("author") or [{}])[0].get("family", "")
                dp = (d.get("issued") or d.get("published") or {}).get("date-parts", [[None]])[0][0]; yr = str(dp)
                r["registry"] = "Crossref"
            r.update(registry_title=t, registry_first_author=au, registry_year=yr)
            r["title_match"] = norm(title)[:40] == norm(t)[:40] or norm(t)[:40] in norm(title) or norm(title)[:40] in norm(t)
            r["author_match"] = norm(author) in norm(au) or norm(au) in norm(author)
            r["year_match"] = abs(int(year) - int(yr)) <= 1 if yr.isdigit() and year.isdigit() else False
            r["resolved"] = True
        except Exception as e:
            r["resolved"] = False; r["error"] = str(e)
        rows.append(r)
        print(key, r.get("resolved"), r.get("title_match"), r.get("author_match"), r.get("year_match"), flush=True)
        time.sleep(0.3)
    json.dump(rows, open(out, "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
