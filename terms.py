"""Extract crossword candidate answers from a day's news articles."""

from __future__ import annotations

import re

MIN_LEN = 4
MAX_LEN = 12

STOPWORDS = frozenset(
    {
        "THE", "AND", "FOR", "WITH", "FROM", "THAT", "THIS", "THESE", "THOSE",
        "HAVE", "HAS", "HAD", "HAVING", "BEEN", "BEING", "WERE", "ARE", "WAS",
        "WILL", "WOULD", "COULD", "SHOULD", "SHALL", "MIGHT", "MUST", "CAN",
        "NOT", "BUT", "NOR", "YET", "SO", "ABOUT", "ABOVE", "ACROSS", "AFTER",
        "AGAIN", "AGAINST", "ALL", "ALMOST", "ALONE", "ALONG", "ALREADY", "ALSO",
        "ALTHOUGH", "ALWAYS", "AMONG", "ANOTHER", "ANY", "ANYBODY", "ANYONE",
        "ANYTHING", "AROUND", "BECAUSE", "BECAME", "BECOME", "BECOMES", "BEFORE",
        "BEGAN", "BEGIN", "BEGINS", "BEHIND", "BELOW", "BETWEEN", "BOTH", "CALL",
        "CALLED", "CAME", "COME", "COMES", "COMING", "COULDNT", "DAY", "DAYS",
        "DID", "DIDNT", "DOES", "DOESNT", "DOING", "DONE", "DOWN", "DURING",
        "EACH", "EARLY", "EITHER", "ELSE", "END", "ENDED", "ENOUGH", "EVEN",
        "EVER", "EVERY", "EVERYONE", "FACE", "FACT", "FAR", "FEW", "FIND",
        "FIRST", "FIVE", "FOUND", "FOUR", "FULL", "FURTHER", "GAVE", "GET",
        "GETS", "GETTING", "GIVE", "GIVEN", "GIVES", "GOING", "GONE", "GOOD",
        "GOT", "GREAT", "HALF", "HAND", "HARD", "HELP", "HER", "HERE", "HERS",
        "HIGH", "HIM", "HIS", "HOW", "HOWEVER", "HUNDRED", "INTO", "ITS",
        "ITSELF", "JUST", "KEEP", "KEY", "KIND", "KNOW", "KNOWN", "LAST",
        "LATE", "LATER", "LEAD", "LEAST", "LEFT", "LESS", "LET", "LIFE",
        "LIKE", "LINE", "LITTLE", "LONG", "LOOK", "LOOKED", "LOOKING", "LOT",
        "LOW", "MADE", "MAIN", "MAKE", "MAKES", "MAKING", "MANY", "MAY", "MAYBE",
        "MEAN", "MEN", "MIGHT", "MILLION", "MORE", "MOST", "MUCH", "NAME",
        "NAMED", "NEAR", "NEED", "NEEDS", "NEVER", "NEW", "NEWS", "NEXT", "NINE",
        "NONE", "NOTHING", "NOW", "NUMBER", "OFF", "OFTEN", "OLD", "ONCE", "ONE",
        "ONES", "ONLY", "OPEN", "ORDER", "OTHER", "OTHERS", "OUR", "OURS", "OUT",
        "OVER", "OWN", "PART", "PAST", "PEOPLE", "PER", "PLACE", "PLAN", "POINT",
        "PUT", "QUITE", "RATHER", "READ", "READY", "REAL", "REALLY", "RIGHT",
        "RUN", "SAID", "SAME", "SAW", "SAY", "SAYING", "SAYS", "SECOND", "SEE",
        "SEEM", "SEEMS", "SEEN", "SET", "SEVEN", "SEVERAL", "SHE", "SHORT",
        "SHOW", "SHOWED", "SHOWS", "SIDE", "SINCE", "SIX", "SMALL", "SOME",
        "SOMEONE", "SOMETHING", "SOON", "STILL", "STOP", "STORY", "SUCH", "SURE",
        "TAKE", "TAKEN", "TAKES", "TAKING", "TELL", "TEN", "THAN", "THEIR",
        "THEIRS", "THEM", "THEN", "THERE", "THEY", "THING", "THINGS", "THINK",
        "THIRD", "THREE", "THROUGH", "THUS", "TIME", "TIMES", "TODAY", "TOLD",
        "TOO", "TOOK", "TOP", "TOWARD", "TOWARDS", "TRUE", "TRY", "TURN", "TWO",
        "UNDER", "UNTIL", "UPON", "USE", "USED", "USING", "VERY", "WANT",
        "WANTS", "WAY", "WEEK", "WEEKS", "WELL", "WENT", "WHAT", "WHEN", "WHERE",
        "WHETHER", "WHICH", "WHILE", "WHO", "WHOM", "WHOSE", "WHY", "WIDE",
        "WITHOUT", "WORK", "WORKING", "WORLD", "YEAR", "YEARS", "YES", "YESTERDAY",
        "YOU", "YOUR", "YOURS",
        # Boilerplate / feed artifacts
        "HTTP", "HTTPS", "WWW", "COM", "ORG", "NET", "BBC", "ESPN", "REUTERS",
        "GETTY", "IMAGE", "IMAGES", "PHOTO", "PHOTOS", "VIDEO", "VIDEOS", "WATCH",
        "CLICK", "SHARE", "FOLLOW", "COOKIE", "COOKIES", "PRIVACY", "POLICY",
        "RIGHTS", "RESERVED", "UPDATED", "PUBLISHED", "SIGN", "SUBSCRIBE",
        "EDITION", "MEDIA", "REPORT", "REPORTS", "REPORTED", "ACCORDING",
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY",
        "SUNDAY", "JANUARY", "FEBRUARY", "MARCH", "APRIL", "JUNE", "JULY",
        "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER", "JAN", "FEB",
        "MAR", "APR", "JUN", "JUL", "AUG", "SEP", "SEPT", "OCT", "NOV", "DEC",
        "BST", "GMT", "UTC", "IST", "EST", "PST", "EDT", "PDT",
        "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
        "ZERO", "TEN", "ALSO", "AMID", "LIVE", "FULL", "BACK", "HOME", "PAGE",
        "SKIP", "CONTENT", "MENU", "SEARCH", "MORE", "BEST", "BIG", "NEXT",
        "CLOSE", "ACCEPT", "TERMS", "HELP", "VIEW", "LIST", "READ", "LINK",
        "ADVERTISEMENT", "ADVERTISING", "RELATED", "TOPICS", "FEATURE", "SOURCE",
        "CHECK", "FREE", "ONLINE", "EMAIL", "COPY", "CAPTION", "PLAY", "AUDIO",
        "LISTEN", "PODCAST", "COMMENTS", "COMMENT", "ACCOUNT", "LOGIN", "LOGOUT",
        "REGISTER", "SERVICE", "SUPPORT", "CONTACT", "ABOUT", "LOCAL", "GLOBAL",
        "EXTERNAL", "RESPONSIBLE", "SITES", "APPROACH", "EXTERNAL", "LINKING",
        "COPYRIGHT", "BROWSER", "SETTINGS", "ENABLE", "JAVASCRIPT", "EXPERIENCE",
    }
)

# Standalone words not glued to digits, letters, or hyphens (rejects fragments of compounds).
_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9\-])[A-Za-z]+(?:'s|'S)?(?![A-Za-z0-9\-])")


def _split_paragraphs(body: str) -> list[str]:
    if not body:
        return []
    chunks = re.split(r"\n\s*\n+", body.strip())
    if len(chunks) == 1:
        chunks = body.strip().splitlines()
    return [c.strip() for c in chunks if c.strip()]


def _iter_clean_tokens(text: str) -> list[tuple[str, bool, bool]]:
    """Yield (raw_word, is_capitalised, is_sentence_start) for valid A-Z words."""
    out: list[tuple[str, bool, bool]] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        if token.lower().endswith("'s"):
            token = token[:-2]
        if not token.isascii() or not token.isalpha():
            continue
        if not (MIN_LEN <= len(token) <= MAX_LEN):
            continue
        start = match.start()
        prefix = text[:start].rstrip()
        sentence_start = not prefix or prefix[-1] in ".!?:;\n\"'("
        is_cap = token[0].isupper()
        out.append((token, is_cap, sentence_start))
    return out


def extract_candidates(day: list[dict]) -> list[dict]:
    """Extract deduplicated crossword candidates from a list of articles."""
    seen: set[str] = set()
    scored: list[tuple[tuple, dict]] = []

    for article in day:
        title = str(article.get("title") or "")
        body = str(article.get("body") or "")
        url = str(article.get("url") or "")
        published_date = str(article.get("published_date") or "")
        topic = str(article.get("topic") or "other")

        headline_tokens = _iter_clean_tokens(title)
        headline_words = {tok.upper() for tok, _, _ in headline_tokens}

        paragraphs = _split_paragraphs(body)
        standalone_body_words = {
            tok.upper()
            for para in paragraphs
            for tok, _, _ in _iter_clean_tokens(para)
        }

        # Track stats within this article in order of appearance.
        stats: dict[str, dict] = {}
        order: list[str] = []

        for tok, is_cap, sent_start in headline_tokens:
            ans = tok.upper()
            if ans in STOPWORDS:
                continue
            if ans not in stats:
                stats[ans] = {
                    "freq": 0,
                    "in_headline": True,
                    "paragraph_index": -1,
                    "cap_hits": 0,
                    "mid_cap_hits": 0,
                }
                order.append(ans)
            stats[ans]["freq"] += 1
            if is_cap:
                stats[ans]["cap_hits"] += 1
                if not sent_start:
                    stats[ans]["mid_cap_hits"] += 1

        for p_idx, para in enumerate(paragraphs):
            for tok, is_cap, sent_start in _iter_clean_tokens(para):
                ans = tok.upper()
                if ans in STOPWORDS:
                    continue
                if ans not in stats:
                    stats[ans] = {
                        "freq": 0,
                        "in_headline": ans in headline_words,
                        "paragraph_index": p_idx,
                        "cap_hits": 0,
                        "mid_cap_hits": 0,
                    }
                    order.append(ans)
                elif stats[ans]["paragraph_index"] == -1:
                    stats[ans]["paragraph_index"] = p_idx
                stats[ans]["freq"] += 1
                if is_cap:
                    stats[ans]["cap_hits"] += 1
                    if not sent_start:
                        stats[ans]["mid_cap_hits"] += 1

        for ans in order:
            if ans in seen:
                continue
            st = stats[ans]
            # The answer must appear standalone in the article body (not headline-only,
            # and not solely as a fragment of a longer alphanumeric/hyphenated token).
            if st["paragraph_index"] < 0 or ans not in standalone_body_words:
                continue
            # Prefer capitalised tokens (proper nouns) and repeated/headline nouns.
            if not (st["in_headline"] or st["mid_cap_hits"] > 0 or st["freq"] >= 2):
                continue
            seen.add(ans)
            candidate = {
                "answer": ans,
                "topic": topic,
                "article_url": url,
                "article_title": title,
                "published_date": published_date,
                "in_headline": bool(st["in_headline"]),
                "paragraph_index": int(st["paragraph_index"]),
                "freq": int(st["freq"]),
                "length": len(ans),
            }
            sort_key = (
                -int(candidate["in_headline"]),
                -int(st["mid_cap_hits"] > 0),
                -candidate["freq"],
                -int(4 <= candidate["length"] <= 8),
                ans,
            )
            scored.append((sort_key, candidate))

    scored.sort(key=lambda item: item[0])
    return [cand for _, cand in scored]


def features(candidate: dict, persona: str) -> dict:
    """Return placeholder feature vector matching the contract interface."""
    beat = persona.removesuffix("_fan")
    return {
        "topic_match": int(candidate.get("topic") == beat),
        "in_headline": int(bool(candidate.get("in_headline"))),
        "paragraph_index": int(candidate.get("paragraph_index", -1)),
        "length": int(candidate.get("length", len(candidate.get("answer", "")))),
        "clue_directness": 0,
        "clue_has_number": 0,
        "clue_has_date": 0,
    }
