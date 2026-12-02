"""
Nightfall Archive NLP Engine
----------------------------
A transparent, zero-dependency retrieval engine for the Mugen anime club chatbot.
Uses CSV-backed knowledge entries, lightweight token normalization, TF-IDF cosine
similarity, and keyword-phrase matching to return strictly grounded answers.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REQUIRED_COLUMNS = ("category", "question", "answer", "keywords")

FALLBACK_ANSWER = (
    "I couldn’t find that in the club guide yet. Try asking about meetings, "
    "membership, events, rules, screenings, recommendations, fees, location, "
    "accessibility, or contact—or reach out directly to the club officers."
)

# Common English function words that add noise without distinguishing club topics.
# Question words like "when" and "where" are intentionally preserved because they
# help distinguish schedule/location questions from format/policy questions.
STOPWORDS = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "me",
        "more",
        "my",
        "need",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "please",
        "say",
        "she",
        "should",
        "so",
        "some",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "us",
        "very",
        "want",
        "was",
        "we",
        "were",
        "what",
        "which",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

# Interrogatives and domain-wide words that help disambiguate rows when paired
# with a real topic term, but should never trigger a match by themselves.
GENERIC_OR_INTERROGATIVE = frozenset({"when", "where", "who", "club", "anime"})

# Small, predictable suffix normalizations for student-facing readability.
_IRREGULAR_MAP = {
    "meetings": "meeting",
    "events": "event",
    "rules": "rule",
    "screenings": "screen",
    "screening": "screen",
    "recommendations": "recommend",
    "recommendation": "recommend",
    "recommended": "recommend",
    "recommending": "recommend",
    "recommends": "recommend",
    "suggestions": "suggest",
    "suggestion": "suggest",
    "suggested": "suggest",
    "joining": "join",
    "joined": "join",
    "joins": "join",
    "members": "member",
    "membership": "member",
    "spoilers": "spoiler",
    "subtitles": "subtitle",
    "subbed": "sub",
    "dubbed": "dub",
    "guests": "guest",
    "friends": "friend",
    "ratings": "rating",
    "policies": "policy",
    "voting": "vote",
    "voted": "vote",
    "votes": "vote",
    "watching": "watch",
    "watched": "watch",
    "watches": "watch",
    "dues": "due",
    "fees": "fee",
    "beginners": "beginner",
    "newcomers": "newcomer",
    "cosplaying": "cosplay",
    "gatherings": "gathering",
    "schedules": "schedule",
    "scheduled": "schedule",
    "activities": "activity",
    "chosen": "choose",
    "choosing": "choose",
    "locations": "location",
    "contacts": "contact",
    "accommodations": "accommodation",
    "accessible": "accessibility",
}


class CSVValidationError(ValueError):
    """Raised when an uploaded or loaded FAQ CSV fails structure validation."""


@dataclass(frozen=True)
class KnowledgeEntry:
    row_number: int
    category: str
    question: str
    answer: str
    keywords: Tuple[str, ...]
    raw_keywords: str


@dataclass(frozen=True)
class SearchMatch:
    entry: KnowledgeEntry
    score: float
    cosine_score: float
    keyword_bonus: float
    matched_terms: Tuple[str, ...]


def normalize_token(token: str) -> str:
    """Normalize a single lowercase alphanumeric token."""
    if token in _IRREGULAR_MAP:
        return _IRREGULAR_MAP[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True) -> List[str]:
    """Extract normalized tokens from free text."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())
    tokens: List[str] = []
    for raw in raw_tokens:
        cleaned = raw.replace("'", "")
        if not cleaned:
            continue
        if remove_stopwords and cleaned in STOPWORDS:
            continue
        norm = normalize_token(cleaned)
        if remove_stopwords and norm in STOPWORDS:
            continue
        tokens.append(norm)
    return tokens


def normalize_phrase(text: str) -> str:
    """Normalize whitespace and punctuation for substring keyword matching."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def parse_csv_knowledge(csv_text: str) -> List[KnowledgeEntry]:
    """
    Parse and validate CSV content into KnowledgeEntry objects.

    Requires headings: category, question, answer, keywords (case-insensitive).
    """
    if not csv_text or not csv_text.strip():
        raise CSVValidationError("The CSV file is empty. Please provide a valid club guide CSV.")

    cleaned_text = csv_text.lstrip("\ufeff")
    reader = csv.reader(io.StringIO(cleaned_text))

    try:
        raw_headers = next(reader)
    except StopIteration as exc:
        raise CSVValidationError("The CSV file has no header row.") from exc

    normalized_headers = [h.strip().lower() for h in raw_headers]
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized_headers]
    if missing:
        raise CSVValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    header_index: Dict[str, int] = {}
    for idx, col in enumerate(normalized_headers):
        if col in REQUIRED_COLUMNS and col not in header_index:
            header_index[col] = idx

    entries: List[KnowledgeEntry] = []
    for row_idx, row in enumerate(reader, start=2):
        # Skip completely blank lines
        if not any(cell.strip() for cell in row):
            continue

        if len(row) < len(raw_headers):
            # Pad short trailing empty cells if needed, but validate required fields below
            row = list(row) + [""] * (len(raw_headers) - len(row))

        category = row[header_index["category"]].strip()
        question = row[header_index["question"]].strip()
        answer = row[header_index["answer"]].strip()
        raw_keywords = row[header_index["keywords"]].strip()

        if not category or not question or not answer:
            raise CSVValidationError(
                f"Row {row_idx} is missing a category, question, or answer. "
                "Please fill in those columns for every entry."
            )

        kw_list = tuple(k.strip() for k in re.split(r"[;,]", raw_keywords) if k.strip())
        entries.append(
            KnowledgeEntry(
                row_number=row_idx,
                category=category,
                question=question,
                answer=answer,
                keywords=kw_list,
                raw_keywords=raw_keywords,
            )
        )

    if not entries:
        raise CSVValidationError(
            "The CSV header is valid, but no FAQ rows were found. Add at least one row."
        )

    return entries


def load_csv_file(path: Path) -> List[KnowledgeEntry]:
    """Load and validate a CSV file from disk using UTF-8 (with BOM support)."""
    content = path.read_text(encoding="utf-8-sig")
    return parse_csv_knowledge(content)


class NightfallRetriever:
    """
    TF-IDF + keyword-phrase retriever grounded strictly in loaded CSV rows.
    """

    def __init__(self, entries: Sequence[KnowledgeEntry], min_score: float = 0.18) -> None:
        if not entries:
            raise ValueError("NightfallRetriever requires at least one KnowledgeEntry.")
        self.entries: List[KnowledgeEntry] = list(entries)
        self.min_score = min_score
        self._idf: Dict[str, float] = {}
        self._doc_freq: Dict[str, int] = {}
        self._doc_vectors: List[Dict[str, float]] = []
        self._doc_norms: List[float] = []
        self._entry_keyword_tokens: List[set[str]] = []
        self._entry_question_tokens: List[set[str]] = []
        self._build_index()

    def _build_index(self) -> None:
        num_docs = len(self.entries)
        doc_term_counts: List[Dict[str, float]] = []
        df_counts: Counter[str] = Counter()

        for entry in self.entries:
            q_tokens = tokenize(entry.question)
            kw_tokens = tokenize(entry.raw_keywords)
            cat_tokens = tokenize(entry.category)
            ans_tokens = tokenize(entry.answer)

            self._entry_question_tokens.append(set(q_tokens))
            self._entry_keyword_tokens.append(set(kw_tokens) | set(cat_tokens))

            # Field-weighted term frequency: question and keywords carry higher weight
            # than the answer body so topical matches rank cleanly.
            tf: Dict[str, float] = {}
            for tok in q_tokens:
                tf[tok] = tf.get(tok, 0.0) + 2.2
            for tok in kw_tokens:
                tf[tok] = tf.get(tok, 0.0) + 2.0
            for tok in cat_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.5
            for tok in ans_tokens:
                tf[tok] = tf.get(tok, 0.0) + 0.7

            doc_term_counts.append(tf)
            for unique_tok in tf.keys():
                df_counts[unique_tok] += 1

        self._doc_freq = dict(df_counts)
        self._idf = {
            tok: math.log((1.0 + num_docs) / (1.0 + df)) + 1.0
            for tok, df in df_counts.items()
        }

        self._doc_vectors = []
        self._doc_norms = []
        for tf in doc_term_counts:
            vec = {tok: weight * self._idf[tok] for tok, weight in tf.items()}
            norm = math.sqrt(sum(val * val for val in vec.values())) or 1.0
            self._doc_vectors.append(vec)
            self._doc_norms.append(norm)

    def _query_vector(self, query_tokens: Sequence[str]) -> Tuple[Dict[str, float], float]:
        tf = Counter(query_tokens)
        vec: Dict[str, float] = {}
        for tok, count in tf.items():
            if tok in self._idf:
                vec[tok] = float(count) * self._idf[tok]
        norm = math.sqrt(sum(val * val for val in vec.values())) or 1.0
        return vec, norm

    def search(self, query: str, top_k: int = 3) -> List[SearchMatch]:
        """Rank all CSV entries against the query and return matches above threshold."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        norm_query_phrase = normalize_phrase(query)
        query_token_set = set(query_tokens)
        q_vec, q_norm = self._query_vector(query_tokens)

        num_docs = len(self.entries)
        scored: List[SearchMatch] = []

        for idx, entry in enumerate(self.entries):
            d_vec = self._doc_vectors[idx]
            d_norm = self._doc_norms[idx]

            dot = sum(val * d_vec.get(tok, 0.0) for tok, val in q_vec.items())
            cosine = dot / (q_norm * d_norm) if q_vec else 0.0

            # Exact keyword phrase or category match bonus (ignore standalone generic/interrogative words)
            phrase_hits: List[str] = []
            for kw in entry.keywords:
                norm_kw = normalize_phrase(kw)
                if not norm_kw or norm_kw in GENERIC_OR_INTERROGATIVE:
                    continue
                if " " in norm_kw and re.search(rf"\b{re.escape(norm_kw)}\b", norm_query_phrase):
                    phrase_hits.append(kw)
                elif norm_kw in query_token_set or normalize_token(norm_kw) in query_token_set:
                    phrase_hits.append(kw)

            cat_norm = normalize_phrase(entry.category)
            cat_toks = set(tokenize(entry.category))
            cat_hit = bool(
                (cat_norm and re.search(rf"\b{re.escape(cat_norm)}\b", norm_query_phrase))
                or (cat_toks & query_token_set)
            )

            kw_overlap = query_token_set & self._entry_keyword_tokens[idx]
            q_overlap = query_token_set & self._entry_question_tokens[idx]

            # Guard against false positives when the only shared word is an interrogative
            # (who/when/where), a ubiquitous domain word (club/anime), or an answer-only filler word.
            overlapping_tokens = set(q_vec.keys()) & set(d_vec.keys())
            specific_tokens = [
                tok for tok in overlapping_tokens if tok not in GENERIC_OR_INTERROGATIVE
            ]
            topical_pool = self._entry_question_tokens[idx] | self._entry_keyword_tokens[idx]
            has_specific_signal = bool(phrase_hits) or any(
                (tok in topical_pool or cosine >= 0.25)
                and self._doc_freq.get(tok, num_docs) <= max(2, int(num_docs * 0.6))
                for tok in specific_tokens
            )

            if not has_specific_signal:
                continue

            keyword_bonus = min(0.22, 0.08 * len(phrase_hits) + (0.06 if cat_hit else 0.0))
            q_union = query_token_set | self._entry_question_tokens[idx]
            q_jaccard = (len(q_overlap) / len(q_union)) if q_union else 0.0
            question_bonus = 0.18 * q_jaccard
            combined_score = min(1.0, cosine + keyword_bonus + question_bonus)

            if combined_score < self.min_score:
                continue

            matched_terms = sorted(
                set(phrase_hits) | kw_overlap | q_overlap | overlapping_tokens
            )
            scored.append(
                SearchMatch(
                    entry=entry,
                    score=round(combined_score, 3),
                    cosine_score=round(cosine, 3),
                    keyword_bonus=round(keyword_bonus, 3),
                    matched_terms=tuple(matched_terms[:6]),
                )
            )

        scored.sort(key=lambda m: (m.score, m.cosine_score, len(m.matched_terms)), reverse=True)
        return scored[:top_k]

    def answer_question(self, query: str) -> Dict[str, object]:
        """
        Return a grounded JSON-serializable response dictionary for the chat API.
        Handles pure social messages (greetings, thanks, farewells) before CSV lookup.
        """
        cleaned = query.strip()
        if not cleaned:
            return {
                "matched": False,
                "mode": "social",
                "answer": "Please type a question about the anime club so I can check the Nightfall Archive.",
                "mugen_note": "My lantern is ready whenever you are!",
                "source": None,
                "web_sources": [],
                "web_search_used": False,
                "related": [],
                "score": 0.0,
            }

        social = classify_social_intent(cleaned)
        if social is not None:
            intent_kind, social_answer, social_note = social
            return {
                "matched": False,
                "mode": "social",
                "social_intent": intent_kind,
                "answer": social_answer,
                "mugen_note": social_note,
                "source": None,
                "web_sources": [],
                "web_search_used": False,
                "related": [],
                "score": 0.0,
            }

        effective_query = strip_greeting_prefix(cleaned) or cleaned
        matches = self.search(effective_query, top_k=3)
        if not matches:
            return {
                "matched": False,
                "mode": "club_guide",
                "answer": FALLBACK_ANSWER,
                "mugen_note": "No matching scroll turned up on that topic—try one of the Mission Board prompts or contact a club officer.",
                "source": None,
                "web_sources": [],
                "web_search_used": False,
                "related": [],
                "score": 0.0,
            }

        top = matches[0]
        related = [
            {
                "category": m.entry.category,
                "question": m.entry.question,
                "score": m.score,
            }
            for m in matches[1:]
            if m.score >= max(self.min_score, top.score * 0.65)
        ]

        note_by_category = {
            "meetings": "Lantern lit—I'll save you a seat at the gathering!",
            "membership": "New travelers are always welcome in the Archive.",
            "events": "Mark your scroll so you don't miss the festivities!",
            "rules": "Every good guild thrives on clear oaths and respect.",
            "screenings": "Bring snacks and settle in before the curtain rises!",
            "recommendations": "Picked straight from the Archive's trusted shelf.",
            "contact": "Send a raven—or reach out through the club's listed channel!",
            "accessibility": "Everyone deserves a comfortable seat in the Archive.",
            "location": "Follow the lantern trail straight to the meeting spot!",
            "fees": "Checked the treasury scroll for you!",
        }
        mugen_note = note_by_category.get(
            top.entry.category.lower(),
            "Retrieved straight from the Nightfall Archive guide!",
        )

        return {
            "matched": True,
            "mode": "club_guide",
            "answer": top.entry.answer,
            "mugen_note": mugen_note,
            "source": {
                "category": top.entry.category,
                "question": top.entry.question,
                "row_number": top.entry.row_number,
                "matched_terms": list(top.matched_terms),
            },
            "web_sources": [],
            "web_search_used": False,
            "score": top.score,
            "cosine_score": top.cosine_score,
            "keyword_bonus": top.keyword_bonus,
            "related": related,
        }

    def summary(self) -> Dict[str, object]:
        """Return metadata about the currently loaded CSV entries."""
        categories: Counter[str] = Counter(e.category for e in self.entries)
        return {
            "total_entries": len(self.entries),
            "categories": [
                {"name": name, "count": count}
                for name, count in sorted(categories.items(), key=lambda item: item[0].lower())
            ],
            "entries": [
                {
                    "row_number": e.row_number,
                    "category": e.category,
                    "question": e.question,
                    "answer": e.answer,
                    "keywords": list(e.keywords),
                }
                for e in self.entries
            ],
        }


_GREETING_EXACT = {
    "hi",
    "hello",
    "hey",
    "hiya",
    "yo",
    "sup",
    "howdy",
    "greetings",
    "konnichiwa",
    "good morning",
    "good afternoon",
    "good evening",
    "hi mugen",
    "hello mugen",
    "hey mugen",
    "hi there",
    "hello there",
    "hey there",
    "whats up",
    "what is up",
    "how are you",
    "hows it going",
    "how is it going",
}

_THANKS_EXACT = {
    "thanks",
    "thank you",
    "thank you so much",
    "thanks a lot",
    "thanks mugen",
    "thank you mugen",
    "thx",
    "ty",
    "tysm",
    "appreciate it",
    "much appreciated",
    "arigato",
    "arigatou",
    "arigato gozaimasu",
}

_FAREWELL_EXACT = {
    "bye",
    "goodbye",
    "good bye",
    "bye bye",
    "see you",
    "see ya",
    "later",
    "catch you later",
    "farewell",
    "good night",
    "goodnight",
    "sayonara",
    "cya",
    "take care",
    "bye mugen",
    "goodbye mugen",
}

_IDENTITY_EXACT = {
    "who are you",
    "what are you",
    "what is mugen",
    "what can you do",
    "help",
}

_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi|hello|hey|hiya|yo|greetings|good\s+(?:morning|afternoon|evening)|konnichiwa)"
    r"(?:\s+(?:there|mugen))?(?:[\s,!.:;-]+)",
    re.IGNORECASE,
)

_CLUB_SPECIFIC_TERMS = frozenset(
    {
        "club",
        "our",
        "meeting",
        "meetings",
        "membership",
        "member",
        "members",
        "join",
        "signup",
        "dues",
        "fee",
        "fees",
        "rule",
        "rules",
        "policy",
        "policies",
        "conduct",
        "guest",
        "guests",
        "visitor",
        "screening",
        "screenings",
        "accessibility",
        "accommodation",
        "accommodations",
        "officer",
        "officers",
        "president",
        "treasurer",
        "location",
        "room",
        "discord",
        "contact",
    }
)

_WEB_SEARCH_PHRASES = (
    "latest",
    "newest",
    "recent",
    "currently",
    "right now",
    "today",
    "this week",
    "this month",
    "this year",
    "this season",
    "release date",
    "air date",
    "airing",
    "next episode",
    "come out",
    "coming out",
    "news",
    "update",
    "trailer",
    "announced",
    "announcement",
    "box office",
    "who won",
    "winner",
    "awards",
    "weather",
    "trending",
    "score",
    "standings",
    "search the web",
    "look up online",
    "web search",
    "on the internet",
)

_YEAR_RE = re.compile(r"\b202[4-9]\b")


def classify_social_intent(query: str) -> Optional[Tuple[str, str, str]]:
    """
    Detect standalone greetings, thanks, farewells, and bot-identity prompts
    before club CSV lookup so social messages receive natural replies.
    """
    norm = normalize_phrase(query)
    if not norm:
        return None

    if norm in _GREETING_EXACT:
        return (
            "greeting",
            "Hey there, traveler! Welcome to the Nightfall Archive—I’m Mugen. "
            "Ask me about anime club meetings, membership, rules, events, screenings, "
            "or just chat about anime in general!",
            "Lanterns lit and ready whenever you want to explore.",
        )

    if norm in _THANKS_EXACT:
        return (
            "thanks",
            "You’re very welcome! Anytime you need club details, anime trivia, or a quick lookup, "
            "the Archive’s lanterns are always burning for you.",
            "Happy to help—let me know if another question sparks!",
        )

    if norm in _FAREWELL_EXACT:
        return (
            "farewell",
            "Safe travels under the midnight sky! Come back to the Nightfall Archive anytime you need club updates or anime talk.",
            "Until next gathering—farewell!",
        )

    if norm in _IDENTITY_EXACT:
        return (
            "identity",
            "I’m Mugen, the guide of the Nightfall Archive! I answer anime club questions directly from our club guide CSV, "
            "can run live web searches for current public info when configured, and chat about anime or general topics.",
            "Pick a Mission Board question below or type anything you’re curious about.",
        )

    return None


def strip_greeting_prefix(query: str) -> str:
    """Remove a leading greeting such as 'Hi Mugen, ' before searching."""
    stripped = _GREETING_PREFIX_RE.sub("", query.strip(), count=1).strip()
    return stripped


def is_club_specific_query(query: str, history: Optional[Sequence[Dict[str, str]]] = None) -> bool:
    """Return True when the user appears to be asking specifically about the anime club."""
    norm = normalize_phrase(query)
    if not norm:
        return False

    words = set(norm.split())
    if words & _CLUB_SPECIFIC_TERMS:
        return True

    club_phrases = (
        "anime club",
        "the club",
        "our club",
        "sign up",
        "bring a friend",
        "bring someone",
        "beginner friendly",
        "club approved",
        "how do i join",
        "when do we meet",
        "where do we meet",
        "what are we watching",
        "what are we screening",
        "upcoming event",
        "upcoming events",
        "suggest an event",
        "propose an event",
    )
    if any(phrase in norm for phrase in club_phrases):
        return True

    # Short follow-ups right after a club-guide turn stay in club mode
    if history and len(words) <= 6:
        last_bot = next((m for m in reversed(history) if m.get("role") == "assistant"), None)
        if last_bot and last_bot.get("mode") == "club_guide":
            followup_cues = {"where", "when", "who", "how", "cost", "fee", "free", "guest", "guests", "time", "room", "link"}
            if words & followup_cues:
                return True

    return False


def needs_web_search(query: str) -> bool:
    """Return True when a non-club question asks for current or live public information."""
    norm = normalize_phrase(query)
    if not norm:
        return False
    if _YEAR_RE.search(norm):
        return True
    return any(phrase in norm for phrase in _WEB_SEARCH_PHRASES)
