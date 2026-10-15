import math
import re

ANSWER_RE = re.compile(r"<\s*answer\b[^>]*>(.*?)<\s*/\s*answer\s*>", flags=re.IGNORECASE | re.DOTALL)
THINK_RE = re.compile(r"<\s*think\b[^>]*>.*?<\s*/\s*think\s*>", flags=re.IGNORECASE | re.DOTALL)
CORRECTION_RE = re.compile(r"<\s*correction\b[^>]*>(.*?)<\s*/\s*correction\s*>", flags=re.IGNORECASE | re.DOTALL)
NUM = r"(\d+(?:\.\d+)?)"
SPAN_RE = re.compile(NUM + r"\s*(?:s|seconds?)?\s*(?:to|-)\s*" + NUM, flags=re.IGNORECASE)
SPAN_ONLY_RE = re.compile(r"^\s*(?:from\s+)?" + NUM + r"\s*(?:s|seconds?)?\s*(?:to|-)\s*" + NUM
                          + r"\s*(?:s|seconds?)?\s*\.?\s*$", flags=re.IGNORECASE)
REFUSAL_WORDING = re.compile(r"\b(not relevant|irrelevant|does not contain|doesn't contain|do not contain|no relevant|"
                             r"not contain|not present|not shown|not depicted|not appear|no segment|inconsistent|"
                             r"not align|not match|no part)\b", flags=re.IGNORECASE)
DECLINED = ("declined", "mixed, declined")
ANSWERED = ("answered", "mixed, answered")


def classify(text, mixed_by_wording=False):
    """Return (call, first span or None)."""
    m = ANSWER_RE.search(THINK_RE.sub("", text))
    if not m:
        return "no answer", None
    ans = m.group(1).replace("\nNIL\n", "").strip()
    spans = SPAN_RE.findall(ans)
    if not spans:
        return "declined", None
    span = [float(spans[0][0]), float(spans[0][1])]
    if SPAN_ONLY_RE.match(ans):
        return "answered", span
    if mixed_by_wording:
        return ("mixed, declined" if REFUSAL_WORDING.search(ans) else "mixed, answered"), span
    c = CORRECTION_RE.search(text)
    nil = c is not None and c.group(1).strip().upper() == "NIL"
    return ("mixed, answered" if nil else "mixed, declined"), span


def iou(a, b):  # RA-RFT's calc_temporal_iou
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(0.0, (a[1] - a[0]) + (b[1] - b[0]) - inter)
    return 0.0 if union == 0.0 else inter / union


def wilson(k, n, z=1.96):
    """95% Wilson interval for k of n, in percent."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
