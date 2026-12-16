"""Shared constants. Change thresholds here, or calibrate them from data (see training/)."""

# Order of the reagent spots on the slide/card, left to right, as the app's framing guide shows it.
# A trained model records the layout it was trained on (info()["reagents"]); this is the default
# when a model doesn't say. The ABO-BTI dataset uses 4 spots: anti-A, anti-B, anti-AB, anti-D.
REAGENTS = ("A", "B", "D")
LAYOUTS = {"ABD": ("A", "B", "D"), "A-B-AB-D": ("A", "B", "AB", "D")}
REAGENT_NAMES = {"A": "anti-A", "B": "anti-B", "AB": "anti-AB", "D": "anti-D"}

# Every image is resized so its longest side is at most this many pixels before analysis.
WORK_SIZE = 1280

# Crop size fed to the classifiers.
CROP_SIZE = 224

# Default "retest" band: a spot whose probability of clumping lies strictly inside (low, high)
# is indeterminate. Training scripts replace this with a band chosen on the validation split.
DEFAULT_RETEST_BAND = (0.2, 0.8)

# Second gate on top of the per-spot band: the group is only reported if the probability that all
# three spots are read correctly (product of per-spot certainties) is at least this.
DEFAULT_MIN_CONFIDENCE = 0.5

DISCLAIMER = (
    "Educational prototype. Not a medical device and not validated for clinical use. "
    "Blood grouping for transfusion must be done and confirmed by a qualified laboratory."
)
