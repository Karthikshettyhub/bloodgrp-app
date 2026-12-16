"""Turn the three spot results into an ABO/Rh group with plain, auditable rules.

    anti-A  anti-B  | ABO          anti-D | Rh
      +       -     |  A             +    | positive
      -       +     |  B             -    | negative
      +       +     |  AB
      -       -     |  O

If the slide also has an anti-AB spot, it must clump exactly when anti-A or anti-B does; if it
disagrees, one of the readings is wrong and the result is "retest".

A spot whose probability lies inside the retest band is "indeterminate"; any indeterminate spot,
or an overall confidence below the minimum, gives status "retest" and no group.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DEFAULT_MIN_CONFIDENCE, DEFAULT_RETEST_BAND, REAGENT_NAMES

ABO_RULES = {(True, False): "A", (False, True): "B", (True, True): "AB", (False, False): "O"}


@dataclass
class SpotCall:
    reagent: str
    probability: float  # P(clumped)
    call: str  # "clumped" | "not clumped" | "indeterminate"


@dataclass
class GroupResult:
    status: str  # "ok" | "retest"
    group: str | None
    abo: str | None
    rh: str | None
    confidence: float
    spots: list[SpotCall]
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def call_spot(p: float, band: tuple[float, float]) -> str:
    low, high = band
    if p >= high:
        return "clumped"
    if p <= low:
        return "not clumped"
    return "indeterminate"


def interpret(
    probs: dict[str, float],
    band: tuple[float, float] = DEFAULT_RETEST_BAND,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> GroupResult:
    """`probs` maps "A"/"B"/"D" (and optionally "AB") to the probability that spot clumped,
    in left-to-right order."""
    missing = [r for r in ("A", "B", "D") if r not in probs]
    if missing:
        raise ValueError(f"missing spot probabilities: {missing}")
    unknown = set(probs) - set(REAGENT_NAMES)
    if unknown:
        raise ValueError(f"unknown reagents: {sorted(unknown)}")
    if not 0.0 <= band[0] <= 0.5 <= band[1] <= 1.0:
        raise ValueError(f"invalid retest band {band}")

    spots = [SpotCall(r, float(p), call_spot(float(p), band)) for r, p in probs.items()]
    # Confidence of the whole call = probability every spot is read correctly (spots independent).
    confidence = float(np.prod([max(s.probability, 1 - s.probability) for s in spots]))

    reasons = [
        f"{REAGENT_NAMES[s.reagent]} spot is unclear (P(clumped) = {s.probability:.2f})."
        for s in spots
        if s.call == "indeterminate"
    ]
    if not reasons and confidence < min_confidence:
        reasons.append(f"Overall confidence {confidence:.2f} is below {min_confidence:.2f}.")
    if reasons:
        return GroupResult("retest", None, None, None, confidence, spots, reasons + ["Repeat the slide test."])

    pos = {s.reagent: s.call == "clumped" for s in spots}
    if "AB" in pos and pos["AB"] != (pos["A"] or pos["B"]):
        expected = "clump" if (pos["A"] or pos["B"]) else "not clump"
        return GroupResult("retest", None, None, None, confidence, spots, [
            f"Spots disagree: anti-AB should {expected} when anti-A is {'+' if pos['A'] else '-'} and "
            f"anti-B is {'+' if pos['B'] else '-'}.", "Repeat the slide test."])
    abo = ABO_RULES[(pos["A"], pos["B"])]
    rh = "positive" if pos["D"] else "negative"
    warnings = []
    if all(pos.values()):
        warnings.append(
            "All three spots clumped. Without a control spot, autoagglutination or rouleaux cannot be "
            "excluded: confirm AB+ in the lab."
        )
    if not pos["D"]:
        warnings.append("Rh negative on a slide test should be confirmed in the lab (weak D is missed by slides).")
    return GroupResult("ok", f"{abo}{'+' if pos['D'] else '-'}", abo, rh, confidence, spots, [], warnings)


def choose_retest_band(
    probs, labels, target_accuracy: float = 0.99, min_margin: float = 0.1, max_margin: float = 0.45
) -> tuple[float, float]:
    """Pick the narrowest symmetric band around 0.5 such that crops OUTSIDE it are classified with
    at least `target_accuracy` on the given (validation) data. Never tune this on the test split.

    `min_margin` keeps a band of at least (0.4, 0.6): a small validation set with zero errors would
    otherwise give a zero-width band and the app would never say "retest"."""
    p = np.asarray(probs, float)
    y = np.asarray(labels).astype(bool)
    for margin in np.arange(min_margin, max_margin + 1e-9, 0.01):
        keep = np.abs(p - 0.5) >= margin
        if keep.sum() == 0:
            break
        if ((p[keep] >= 0.5) == y[keep]).mean() >= target_accuracy:
            return (round(float(0.5 - margin), 2), round(float(0.5 + margin), 2))
    return (round(0.5 - max_margin, 2), round(0.5 + max_margin, 2))
