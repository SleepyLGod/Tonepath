"""Deterministic state path planning."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import cache

from tonepath.models import SessionPhase, SessionPlan, SessionRequest, TimeMode


DEFAULT_DURATION_SEC = 30 * 60
SOURCE_STATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "tired": ("困", "累", "疲惫", "刚睡醒", "tired", "sleepy", "woke up", "just woke"),
    "irritated": ("烦", "焦躁", "焦虑", "散", "乱", "anxious", "stressed", "irritated", "scattered"),
    "low": ("难过", "孤独", "emo", "低落", "feel low", "feeling low", "lonely", "sad"),
}
TARGET_STATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "uplift": (
        "开心一点",
        "快乐一点",
        "高兴一点",
        "温暖一点",
        "托起来",
        "被安慰",
        "安慰",
        "cheer up",
        "gently uplifting",
        "uplifting",
        "lift my mood",
        "feel warmer",
        "warm",
        "less sad",
    ),
    "energized": (
        "提神",
        "醒脑",
        "启动",
        "清醒",
        "动力",
        "energize",
        "energized",
        "energizing",
        "wake up",
        "wake me up",
        "alert",
        "motivation",
        "start a task",
    ),
    "calm": (
        "冷静",
        "睡",
        "放松",
        "平静",
        "冥想",
        "calm down",
        "calmer",
        "calm",
        "calming",
        "relax",
        "relaxing",
        "relaxed",
        "relaxation",
        "sleep",
        "sleeping",
        "fall asleep",
        "falling asleep",
        "meditate",
    ),
    "steady": (
        "整理房间",
        "做家务",
        "整理资料",
        "有节奏",
        "稳定",
        "收尾",
        "clean my room",
        "chores",
        "organize files",
        "rhythmic",
        "steady",
        "wrap up",
    ),
    "focus": (
        "专注",
        "写代码",
        "学习",
        "工作",
        "论文",
        "深度工作",
        "阅读",
        "focus",
        "focused",
        "focusing",
        "code",
        "coding",
        "study",
        "studying",
        "write a paper",
        "paper",
        "deep work",
        "read quietly",
    ),
}
_SLEEP_CONTEXT = re.compile(r"睡醒|(?<![a-z])i(?: am|['’]m) falling asleep(?![a-z])", re.IGNORECASE)
_GOAL_SHIFT = re.compile(
    r"(?:但是?|不过)\s*(?=我?(?:需要|想|要|希望))|"
    r"\bbut\s+(?=(?:i\s+)?(?:need|want|help me)\b)",
    re.IGNORECASE,
)
_NO_VOCALS = re.compile(
    r"纯音乐(?!以外)|(?:不要|不想要?|不需要|不用|没|无|(?<!特)别|避免)\s*(?:有|带|出现|听到?|放)?\s*(?:人声|歌词)|"
    r"(?<![a-z])(?:instrumentals?|(?:no|without|avoid|don['’]t want)\s+(?:any\s+)?(?:vocals?|lyrics|singing))(?![a-z])",
    re.IGNORECASE,
)
# Match only the words immediately before a cue. A negation must not cancel
# another goal later in the sentence ("no vocals, help me wake up").
_NEGATED = re.compile(
    r"(?:(?:不想要?|不要|不需要|不用|不一定要|不是|没有|(?<!特)别|避免)(?:让[我人]|听|来|放)?(?:太|再)?|"
    r"(?<![a-z])(?:not|no|without|avoid|don['’]t|doesn['’]t)"
    r"(?:\s+(?:want|need|have)(?:\s+it)?)?(?:\s+(?:to|for))?(?:\s+(?:be|make me))?(?:\s+(?:too|necessarily))?)\s*\Z",
    re.IGNORECASE,
)
QUIET_KEYWORDS = (
    "安静",
    "低刺激",
    "别太吵",
    "不要太吵",
    "不太吵",
    "不吵",
    "quiet",
    "quietly",
    "quieter",
    "low stimulation",
    "low-stimulation",
    "not loud",
    "not too loud",
)
_AVOID_GLOOM = re.compile(
    r"(?:不要|(?<!特)别|不想听|避免|不)(?:太|那么|很)?压抑|"
    r"\b(?:not|no|nothing|avoid|without(?: making it)?|don['’]t want)\s+"
    r"(?:(?:anything|something)\s+)?(?:too\s+)?gloomy\b",
    re.IGNORECASE,
)
CHINESE_DIGITS: dict[str, int] = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
ENGLISH_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


_NUMBER_WORDS = "|".join(sorted(ENGLISH_NUMBERS, key=len, reverse=True))
_TIME = re.compile(
    r"半个?小时|\bhalf (?:an? )?hour\b|"
    rf"(?P<number>\d+|[零一二两三四五六七八九十]+|\b(?:{_NUMBER_WORDS})(?:[- ](?:{_NUMBER_WORDS}))?\b)"
    r"[\s-]*(?P<unit>分钟|分(?!贝|数)|个?小时|(?:hours?|hrs?|h|minutes?|mins?|m)(?![a-z]))",
    re.IGNORECASE,
)


def parse_request(prompt: str) -> SessionRequest:
    """Parse a user prompt into a state-transition request."""

    duration_sec, time_mode = parse_timing(prompt)
    source_state = infer_source_state(prompt)
    target_state = infer_target_state(prompt)
    no_vocals = _has_cue(prompt, _NO_VOCALS)
    quiet = contains_any(prompt, QUIET_KEYWORDS)
    return SessionRequest(
        prompt=prompt,
        source_state=source_state,
        target_state=target_state,
        duration_sec=duration_sec,
        no_vocals=no_vocals,
        quiet=quiet,
        time_mode=time_mode,
        avoid_gloom=bool(_AVOID_GLOOM.search(prompt)),
    )


def plan_session(prompt: str) -> SessionPlan:
    """Create a deterministic state-transition listening path."""

    request = parse_request(prompt)
    phases = build_phases(request)
    return SessionPlan(request=request, phases=tuple(phases))


def request_constraints(request: SessionRequest) -> list[str]:
    """Return stable public constraint labels for a parsed request."""

    constraints: list[str] = []
    if request.no_vocals:
        constraints.append("avoid_vocals")
    if request.quiet:
        constraints.append("low_stimulation")
    if request.avoid_gloom:
        constraints.append("avoid_gloom")
    if request.target_state == "uplift" or contains_any(request.prompt, TARGET_STATE_KEYWORDS["uplift"]):
        constraints.append("gentle_uplift")
    return constraints


def parse_timing(prompt: str) -> tuple[int, TimeMode]:
    """Distinguish a listening duration from a deadline attached to a time phrase."""

    text = prompt.lower()
    for match in _TIME.finditer(text):
        number, unit = match.groups()
        if number is None:
            seconds = 1800
        else:
            if number.isdecimal():
                value = int(number)
            elif number.isascii():
                value = parse_english_number(number)
            else:
                value = parse_chinese_number(number)
            if not value:
                continue
            seconds = value * (3600 if unit.startswith("h") or unit.endswith("小时") else 60)
        before, after = text[:match.start()], text[match.end():]
        if re.search(r"\b(?:in|within|after)\s+$", before) or re.match(r"\s*(?:之?后|以?内|之内|later\b)", after):
            return seconds, "arrival"
        return seconds, "duration"
    return DEFAULT_DURATION_SEC, "default"


def infer_source_state(prompt: str) -> str:
    """Infer the user's starting state from the prompt."""

    for state, keywords in SOURCE_STATE_KEYWORDS.items():
        if contains_any(prompt, keywords):
            return state
    return "unspecified"


def infer_target_state(prompt: str) -> str:
    """Infer the user's target state from the prompt."""

    # A description of the current state isn't a request to sleep.
    prompt = _SLEEP_CONTEXT.sub(" ", prompt)
    # Prefer a revised goal, but keep the original if the user only adds a constraint.
    for clause in reversed(_GOAL_SHIFT.split(prompt)):
        if contains_any(clause, ("lift",)) and "lift my mood" not in clause.lower() and infer_source_state(prompt) != "low":
            return "energized"
        for state in ("energized", "calm", "steady", "focus", "uplift"):
            if contains_any(clause, TARGET_STATE_KEYWORDS[state]):
                return state
    return "steady"


@cache
def _keyword_pattern(keywords: tuple[str, ...]) -> re.Pattern[str]:
    # English words can sit directly next to Chinese characters, but not inside
    # another English word (e.g. "sleep" in "sleepy").
    alternatives = [
        rf"(?<![a-z]){re.escape(word)}(?![a-z])" if word.isascii() else re.escape(word)
        for word in sorted(keywords, key=len, reverse=True)
    ]
    return re.compile("|".join(alternatives), re.IGNORECASE)


def _has_cue(prompt: str, pattern: re.Pattern[str]) -> bool:
    # A later positive mention can still count after a negated one.
    return any(
        not _NEGATED.search(prompt, 0, match.start())
        for match in pattern.finditer(prompt)
    )


def contains_any(prompt: str, keywords: tuple[str, ...]) -> bool:
    """Return whether any keyword occurs outside an explicit negation."""

    return _has_cue(prompt, _keyword_pattern(keywords))


def parse_chinese_number(value: str) -> int:
    """Parse a small Chinese integer used in duration phrases."""

    if value == "十":
        return 10
    if "十" in value:
        tens, _, ones = value.partition("十")
        tens_value = CHINESE_DIGITS.get(tens, 1) if tens else 1
        ones_value = CHINESE_DIGITS.get(ones, 0) if ones else 0
        return tens_value * 10 + ones_value
    return sum(CHINESE_DIGITS[char] for char in value)


def parse_english_number(value: str) -> int | None:
    """Parse a small English integer used in duration phrases."""

    normalized = value.lower().replace("-", " ")
    if normalized in ENGLISH_NUMBERS:
        return ENGLISH_NUMBERS[normalized]
    parts = normalized.split()
    if len(parts) == 2 and parts[0] in ENGLISH_NUMBERS and parts[1] in ENGLISH_NUMBERS:
        tens = ENGLISH_NUMBERS[parts[0]]
        ones = ENGLISH_NUMBERS[parts[1]]
        if tens >= 20 and ones < 10:
            return tens + ones
    return None


def build_phases(request: SessionRequest) -> list[SessionPhase]:
    """Build phase targets for a listening path."""

    total = request.duration_sec
    # An arrival is a boundary, not an invented duration for the landing song.
    if request.time_mode == "arrival":
        first = total if request.target_state == "steady" else total // 2
        second = total
    else:
        first = total // 4
        second = max(total // 3, first + min(60, total // 4))
    vocal_policy = "avoid" if request.no_vocals else "allow"

    if request.target_state == "focus":
        return quiet_adjusted_phases(request, [
            SessionPhase("decompress", 0, first, 0.35, 0.45, 0.35, vocal_policy),
            SessionPhase("stabilize", first, second, 0.45, 0.55, 0.45, vocal_policy),
            SessionPhase("focus", second, total, 0.5, 0.6, 0.5, vocal_policy),
        ])
    if request.target_state == "calm":
        return quiet_adjusted_phases(request, [
            SessionPhase("soften", 0, first, 0.3, 0.45, 0.3, vocal_policy),
            SessionPhase("settle", first, second, 0.25, 0.55, 0.25, vocal_policy),
            SessionPhase("calm", second, total, 0.2, 0.6, 0.2, vocal_policy),
        ])
    if request.target_state == "uplift":
        return quiet_adjusted_phases(request, [
            SessionPhase("hold", 0, first, 0.28, 0.48, 0.3, vocal_policy),
            SessionPhase("stabilize", first, second, 0.35, 0.58, 0.38, vocal_policy),
            SessionPhase("lift", second, total, 0.42, 0.68, 0.45, vocal_policy),
        ])
    if request.target_state == "energized":
        return [
            SessionPhase("warmup", 0, first, 0.45, 0.5, 0.45, vocal_policy),
            SessionPhase("lift", first, second, 0.6, 0.6, 0.65, vocal_policy),
            SessionPhase("energize", second, total, 0.7, 0.65, 0.75, vocal_policy),
        ]
    return quiet_adjusted_phases(request, [
        SessionPhase("orient", 0, first, 0.4, 0.5, 0.4, vocal_policy),
        SessionPhase("steady", first, total, 0.45, 0.55, 0.45, vocal_policy),
    ])


def quiet_adjusted_phases(request: SessionRequest, phases: list[SessionPhase]) -> list[SessionPhase]:
    """Lower phase targets when the user asks for quiet or low stimulation."""

    if not request.quiet:
        return phases
    adjusted: list[SessionPhase] = []
    for phase in phases:
        if phase.label in {"soften", "settle", "calm"}:
            adjusted.append(lower_phase_targets(phase, amount=0.08))
        elif phase.label in {"decompress", "focus"}:
            adjusted.append(lower_phase_targets(phase, amount=0.08))
        elif phase.label == "stabilize":
            adjusted.append(lower_phase_targets(phase, amount=0.06))
        elif phase.label in {"orient", "steady", "hold", "lift"}:
            adjusted.append(lower_phase_targets(phase, amount=0.06))
        else:
            adjusted.append(phase)
    return adjusted


def lower_phase_targets(phase: SessionPhase, amount: float) -> SessionPhase:
    """Return a phase with lower arousal and energy targets."""

    return replace(
        phase,
        target_arousal=max(phase.target_arousal - amount, 0.1),
        target_energy=max(phase.target_energy - amount, 0.1),
    )
