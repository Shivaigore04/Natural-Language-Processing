"""Entity, relation and value extraction from contracts (requirements A and E)."""
import re

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MONTH_NO = {m.lower(): i + 1 for i, m in enumerate(MONTHS.split("|"))}
DATE_RE = re.compile(rf"\b(?:{MONTHS}) +\d{{1,2}}(?:st|nd|rd|th)?,? +\d{{4}}\b"
                     rf"|\b\d{{1,2}}(?:st|nd|rd|th)? +(?:day of +)?(?:{MONTHS}),? +\d{{4}}\b"
                     r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b", re.I)
MONEY_RE = re.compile(r"(?:US ?\$|\$|€|£|\bUSD ?|\bEUR ?) ?\d[\d,]*(?:\.\d+)?(?: (?:million|billion))?", re.I)
DURATION_RE = re.compile(r"\b(?:[a-z]+[- ])?(?:[a-z]+ )?\(?(\d{1,3})\)? *(business days?|days?|weeks?|months?|years?)\b", re.I)
WORD_DURATION_RE = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|thirty|sixty|ninety)[- ](?:\(\d+\) ?)?(days?|weeks?|months?|years?)\b", re.I)
PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)? ?(?:%|percent)", re.I)
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "twelve": 12, "thirty": 30, "sixty": 60, "ninety": 90}
JURISDICTIONS = """Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|
Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|
Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|
South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|England|Wales|
China|PRC|Hong Kong|Canada|Ontario|British Columbia|Quebec|Alberta|Israel|Germany|France|Japan|India|Singapore|Switzerland|
Netherlands|Ireland|Australia|Italy|Spain|Sweden|Korea|Taiwan""".replace("\n", "").split("|")
LAW_RE = re.compile(r"\b(?:" + "|".join(sorted(JURISDICTIONS, key=len, reverse=True)) + r")\b")
ORG_RE = re.compile(r"\b[A-Z][\w&.'-]*(?:,? (?:[A-Z&][\w&.'-]*|of|and)){0,5},? (?:Inc|INC|Corp|CORP|Corporation|LLC|L\.L\.C|Ltd|LTD|Limited|L\.P|LP|PLC|GmbH|S\.A|AG)\b\.?")

def find_entities(text):
    return {"ORG": list(dict.fromkeys(ORG_RE.findall(text))), "DATE": DATE_RE.findall(text), "MONEY": MONEY_RE.findall(text),
            "PERCENT": PERCENT_RE.findall(text), "JURISDICTION": list(dict.fromkeys(LAW_RE.findall(text)))}

def parse_date(text):
    """Any of the recognised date styles -> 'YYYY-MM-DD' ('' if none)."""
    match = DATE_RE.search(text or "")
    if not match:
        return ""
    value = match[0]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return value
    slash = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", value)
    if slash:
        month, day, year = (int(x) for x in slash.groups())
        year += 0 if year > 99 else (2000 if year < 50 else 1900)
    else:
        name = re.search(MONTHS, value, re.I)[0].lower()
        numbers = [int(n) for n in re.findall(r"\d+", value)]
        month, day, year = MONTH_NO[name], numbers[0], numbers[-1]
    return f"{year:04d}-{month:02d}-{day:02d}" if 1 <= month <= 12 and 1 <= day <= 31 else ""

def durations(text):
    """Time spans in days, e.g. 'thirty (30) days' -> 30, '2 years' -> 730."""
    days = {"day": 1, "business day": 1, "week": 7, "month": 30, "year": 365}
    found = [(int(n), u) for n, u in DURATION_RE.findall(text)]
    found += [(WORDS[n.lower()], u) for n, u in WORD_DURATION_RE.findall(text)]
    return sorted({n * days[u.lower().rstrip("s")] for n, u in found})

def clause_value(category, text):
    """Comparable value stated by a clause: (normalised value, text as written) or None."""
    if category == "Governing Law":
        found = LAW_RE.search(text)
        if found and re.search(r"govern|construed|interpret|laws? of", text, re.I):
            return ("China" if found[0] == "PRC" else found[0]), found[0]
    elif category in ("Agreement Date", "Effective Date", "Expiration Date"):
        date = parse_date(text)
        if date:
            return date, DATE_RE.search(text)[0]
    elif category in ("Notice Period To Terminate Renewal", "Renewal Term", "Warranty Duration"):
        anchor = {"Notice Period To Terminate Renewal": r"notice", "Renewal Term": r"renew|extend",
                  "Warranty Duration": r"warrant"}[category]
        found = durations(text)
        if found and re.search(anchor, text, re.I):
            number = min(found)
            return number, f"{number} days"
    elif category == "Cap On Liability":
        money = MONEY_RE.search(text)
        if money and re.search(r"liabilit", text, re.I):
            digits = float(re.search(r"\d[\d,]*(?:\.\d+)?", money[0])[0].replace(",", ""))
            scale = 1e9 if "billion" in money[0].lower() else 1e6 if "million" in money[0].lower() else 1
            return digits * scale, money[0]
    return None

def scope_of(text):
    """What a value applies to: a notice 'for breach' is a different thing from one 'to prevent renewal'."""
    for label, pattern in (("renewal", r"renew|extend"), ("breach", r"breach|default|cure"),
                           ("convenience", r"convenience|without cause|for any reason"), ("insolvency", r"insolven|bankrupt")):
        if re.search(pattern, text, re.I):
            return label
    return ""

def limited_subject(text):
    """'' if a governing-law sentence covers the whole agreement, otherwise the narrower matter it covers."""
    found = re.search(r"([^.;:]{3,90}?)\s+(?:shall|will|is|are)\s+(?:be\s+)?(?:governed|construed|interpreted)", text, re.I)
    if not found or re.search(r"agreement|contract|hereof|hereunder|herein|amendment|^\W*it\b", found[1], re.I):
        return ""
    return " ".join(found[1].lower().split()[-8:])
