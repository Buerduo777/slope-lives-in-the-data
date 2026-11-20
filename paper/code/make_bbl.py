"""Generate a natbib-compatible main.bbl from refs.bib (arXiv does not run BibTeX)."""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()
entries = []
for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", src, re.S):
    typ, key, body = m.group(1), m.group(2).strip(), m.group(3)
    fields = {f.group(1).lower(): f.group(2).strip() for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body)}
    entries.append((typ, key, fields))


def surname(a):
    a = a.strip()
    if a.startswith("{") and a.endswith("}"):
        return a
    return a.split(",")[0].strip() if "," in a else a.split()[-1]


def short_authors(auth):
    names = [x.strip() for x in auth.split(" and ")]
    if "others" in names or len(names) > 2:
        return surname(names[0]) + " et~al."
    if len(names) == 2:
        return surname(names[0]) + " and " + surname(names[1])
    return surname(names[0])


def full_authors(auth):
    names = []
    for x in auth.split(" and "):
        x = x.strip()
        if x == "others":
            names.append("others")
            continue
        if "," in x and not x.startswith("{"):
            last, first = [y.strip() for y in x.split(",", 1)]
            x = f"{first} {last}"
        names.append(x)
    if names[-1] == "others":
        return ", ".join(names[:-1]) + ", et~al."
    return ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1] if len(names) > 1 else names[0]


def sortkey(e):
    return (surname(e[2]["author"].split(" and ")[0]).strip("{}").lower(), e[2].get("year", ""))


out = ["\\begin{thebibliography}{%d}" % len(entries),
       "\\providecommand{\\natexlab}[1]{#1}",
       "\\providecommand{\\url}[1]{\\texttt{#1}}", ""]
for typ, key, f in sorted(entries, key=sortkey):
    lab = f"{short_authors(f['author'])}({f['year']})"
    venue = f.get("journal") or f.get("booktitle") or ""
    venue = f"\\emph{{{venue}}}" if venue else ""
    line = f"\\bibitem[{{{lab}}}]{{{key}}}\n{full_authors(f['author'])}.\n\\newblock {f['title']}.\n\\newblock {venue}, {f['year']}.\n"
    out.append(line)
out.append("\\end{thebibliography}")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")
print(len(entries), "entries")
