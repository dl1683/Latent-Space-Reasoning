"""Shared D2 lexical feature and group-level overlap definitions."""
import re

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset("""a an and are as at be been being but by can could did do does doing for
from had has have how i if in into is it its may me might more most must my no of on once
or our out over same shall she should so some than that the their them then there these
they this those to too under up us very via was we were what when where which who whom
why will with would you your he his her him not about before after all any only also""".split())


def words(text):
    return {m.group().casefold() for m in TOKEN.finditer(text)
            if len(m.group()) >= 2 and m.group().casefold() not in STOP}


def zero_overlap(query_words, alternative_words):
    """An available obligation is zero-overlap only if every alternative is."""
    alternatives = tuple(alternative_words)
    return bool(alternatives) and all(not query_words & terms for terms in alternatives)
