"""Page count and character counts of the built PDF (VISAPP limits: 12 pages, 10,000-50,000 characters excluding whitespace).
usage: python tools/paper_stats.py [pocketsign.pdf]"""
import re, sys, fitz
pdf = sys.argv[1] if len(sys.argv) > 1 else "pocketsign.pdf"
doc = fitz.open(pdf); text = "".join(p.get_text() for p in doc)
nows = lambda t: len(re.sub(r"\s", "", t))
cut = text.find("REFERENCES")
print(f"pages: {doc.page_count}")
print(f"chars incl. whitespace: {len(text):,}")
print(f"chars excl. whitespace: {nows(text):,}")
print(f"chars excl. whitespace up to REFERENCES: {nows(text[:cut]):,}" if cut >= 0 else "REFERENCES heading not found")
