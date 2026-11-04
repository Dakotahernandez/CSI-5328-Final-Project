"""The search result format.

Search ranks passages. Each result also names its case, so a reader can open
the whole opinion, while generation and the quote check see only the passage.
A score orders one search's results; it does not show that a passage is right,
and scores from different retrievers are not comparable.
"""

from __future__ import annotations

import re
import sqlite3

from pydantic import BaseModel, computed_field

_ORDINALS = {
    "First": "1st", "Second": "2d", "Third": "3d", "Fourth": "4th", "Fifth": "5th",
    "Sixth": "6th", "Seventh": "7th", "Eighth": "8th", "Ninth": "9th", "Tenth": "10th",
    "Eleventh": "11th", "District of Columbia": "D.C.", "Federal": "Fed.",
}
_STATES = {
    "Alabama": "Ala.", "Alaska": "Alaska", "Arizona": "Ariz.", "Arkansas": "Ark.",
    "California": "Cal.", "Colorado": "Colo.", "Connecticut": "Conn.", "Delaware": "Del.",
    "Columbia": "D.C.", "Florida": "Fla.", "Georgia": "Ga.", "Hawaii": "Haw.", "Idaho": "Idaho",
    "Illinois": "Ill.", "Indiana": "Ind.", "Iowa": "Iowa", "Kansas": "Kan.", "Kentucky": "Ky.",
    "Louisiana": "La.", "Maine": "Me.", "Maryland": "Md.", "Massachusetts": "Mass.",
    "Michigan": "Mich.", "Minnesota": "Minn.", "Mississippi": "Miss.", "Missouri": "Mo.",
    "Montana": "Mont.", "Nebraska": "Neb.", "Nevada": "Nev.", "New Hampshire": "N.H.",
    "New Jersey": "N.J.", "New Mexico": "N.M.", "New York": "N.Y.", "North Carolina": "N.C.",
    "North Dakota": "N.D.", "Ohio": "Ohio", "Oklahoma": "Okla.", "Oregon": "Or.",
    "Pennsylvania": "Pa.", "Puerto Rico": "P.R.", "Rhode Island": "R.I.",
    "South Carolina": "S.C.", "South Dakota": "S.D.", "Tennessee": "Tenn.", "Texas": "Tex.",
    "Utah": "Utah", "Vermont": "Vt.", "Virginia": "Va.", "Washington": "Wash.",
    "West Virginia": "W. Va.", "Wisconsin": "Wis.", "Wyoming": "Wyo.",
}
_FIXED_COURTS = {
    "Supreme Court of the United States": "U.S.",
    "United States Court of Claims": "Ct. Cl.",
    "United States Tax Court": "T.C.",
    "United States Court of Customs and Patent Appeals": "C.C.P.A.",
    "United States Court of International Trade": "Ct. Int'l Trade",
    "United States Court of Military Appeals": "C.M.A.",
}
_CIRCUIT = re.compile(r"United States Court of Appeals for the (.+?)(?: Circuit)?$")
_PANEL = re.compile(r"United States Bankruptcy Appellate Panel for the (.+?) Circuit$")
_TRIAL = re.compile(
    r"United States (District|Bankruptcy) Court for the "
    r"(?:(Northern|Southern|Eastern|Western|Middle|Central) )?District of (?:the )?(.+)$"
)


def _district(direction: str | None, state: str) -> str | None:
    abbreviation = _STATES.get(state)
    if abbreviation is None:
        return None
    prefix = f"{direction[0]}.D." if direction else "D."
    # "S.D.N.Y." closes up, while "W.D. Pa." keeps its space.
    closed = re.match(r"^[A-Z]\.[A-Z]\.", abbreviation)
    return f"{prefix}{abbreviation}" if closed else f"{prefix} {abbreviation}"


def court_label(court: str | None) -> str | None:
    """Citation form of a court's full name, or the name itself if unrecognized."""
    if court is None:
        return None
    name = court.strip()
    if name in _FIXED_COURTS:
        return _FIXED_COURTS[name]
    if match := _PANEL.match(name):
        ordinal = _ORDINALS.get(match[1])
        return f"B.A.P. {ordinal} Cir." if ordinal else court
    if match := _CIRCUIT.match(name):
        ordinal = _ORDINALS.get(match[1])
        return f"{ordinal} Cir." if ordinal else court
    if match := _TRIAL.match(name):
        district = _district(match[2], match[3])
        if district is None:
            return court
        return f"Bankr. {district}" if match[1] == "Bankruptcy" else district
    return court


class CaseSummary(BaseModel):
    case_id: str
    case_name: str | None
    reporter_cite: str | None
    court: str | None
    decision_date: str | None

    @computed_field
    @property
    def court_label(self) -> str | None:
        return court_label(self.court)


class CaseDetail(CaseSummary):
    # NULL when no whole opinion could be matched to this case.
    full_text: str | None


class SearchResult(BaseModel):
    rank: int
    score: float
    passage_id: str
    text: str
    # Offsets into CaseDetail.full_text for highlighting; NULL if not located there.
    char_start: int | None
    char_end: int | None
    case: CaseSummary


class SearchResponse(BaseModel):
    question: str
    results: list[SearchResult]


def _summary(row: sqlite3.Row) -> CaseSummary:
    return CaseSummary(
        case_id=row["case_id"],
        case_name=row["case_name"],
        reporter_cite=row["reporter_cite"],
        court=row["court"],
        decision_date=row["decision_date"],
    )


def build_results(conn: sqlite3.Connection, hits: list[tuple[str, float]]) -> list[SearchResult]:
    """Turn a retriever's ranked ``(chunk_id, score)`` hits into results.

    A hit with no stored passage means the index and database are out of sync,
    so it raises rather than quietly dropping a result and shifting the ranks.
    """
    if not hits:
        return []
    placeholders = ", ".join("?" for _ in hits)
    rows = conn.execute(
        f"""
        SELECT chunks.chunk_id, chunks.text, chunks.char_start, chunks.char_end,
               cases.case_id, cases.case_name, cases.reporter_cite, cases.court,
               cases.decision_date
        FROM chunks JOIN cases ON cases.case_id = chunks.case_id
        WHERE chunks.chunk_id IN ({placeholders})
        """,
        [chunk_id for chunk_id, _ in hits],
    ).fetchall()
    by_id = {row["chunk_id"]: row for row in rows}

    results: list[SearchResult] = []
    for rank, (chunk_id, score) in enumerate(hits, 1):
        row = by_id.get(chunk_id)
        if row is None:
            raise ValueError(f"Search hit {chunk_id!r} is not in the database")
        results.append(
            SearchResult(
                rank=rank,
                score=score,
                passage_id=chunk_id,
                text=row["text"],
                char_start=row["char_start"],
                char_end=row["char_end"],
                case=_summary(row),
            )
        )
    return results


def get_case(conn: sqlite3.Connection, case_id: str) -> CaseDetail | None:
    """Fetch one whole case, or None if it is not stored."""
    row = conn.execute(
        """
        SELECT case_id, case_name, reporter_cite, court, decision_date, full_text
        FROM cases WHERE case_id = ?
        """,
        (case_id,),
    ).fetchone()
    if row is None:
        return None
    return CaseDetail(**_summary(row).model_dump(), full_text=row["full_text"])
