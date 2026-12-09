"""How an AI answer is combined with the evidence. Pure functions, unit-tested without a model."""
from __future__ import annotations


def candidates_payload(fam_cands: list[dict], families: dict, k: int, only_family: str | None = None) -> list[dict]:
    """The top-k family candidates (by evidence score) with names and variants, for the prompt."""
    ids = [only_family] if only_family else [c["id"] for c in fam_cands[:k]]
    out = []
    for fid in ids:
        f = families.get(fid)
        if f is None:
            continue
        out.append({"family": f.id, "name": f.name, "issuer": getattr(f, "issuer", None), "country": f.country,
                    "variants": [{"id": v.id, "name": v.name} for v in f.variants]})
    return out


def blend(cands: list[dict], pick: str | None, confidence: float, weight: float) -> list[dict]:
    """Signal mode: score' = (1 - weight) * score + weight * ai, where ai = confidence for the AI's pick
    and 0 for the others. No usable AI answer (pick None) leaves every score unchanged: a missing
    signal is not evidence against a card. Returns a new list sorted by the new score."""
    if pick is None or weight <= 0:
        return cands
    out = []
    for c in cands:
        s_ai = confidence if c["id"] == pick else 0.0
        out.append({**c, "score": round((1 - weight) * c["score"] + weight * s_ai, 3),
                    "signals": {**c.get("signals", {}), "ai": round(s_ai, 3)}})
    out.sort(key=lambda c: -c["score"])
    return out
