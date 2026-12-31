"""Deterministic state path planning."""

from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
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
# Only split a stated starting point from a goal. A bare activity such as
# "工作三十分钟，想开心一点" is itself the goal, not a description of the listener.
_TRANSITION = re.compile(r"^\s*(?:我?想?从(.+?)到|from\s+(.+?)\s+to\s+)", re.IGNORECASE)
_CURRENT = re.compile(
    r"(?:^|[，,。.;；]|但是?|\bbut\b)\s*(?:我?(?:现在|目前|已经|感觉|正在)|我在|"
    r"i(?: am|['’]m| feel)\b|currently\b)|^\s*我?(?:很|有点)", re.IGNORECASE,
)
_FEELING = re.compile(r"很|有点|感觉|已经|\bi(?: am|['’]m| feel)\b", re.IGNORECASE)
_GOAL_START = re.compile(
    r"[，,。.;；]|(?<!冥)想|我要|需要|希望|打算|准备|帮我|让我|进入|先|"
    r"\b(?:want|need|would like|help me|make me|get me|trying to)\b",
    re.IGNORECASE,
)
_CURRENT_STATES = {
    "calm": ("平静", "冷静", "放松", "calm", "relaxed"),
    "energized": ("清醒", "alert", "energized"),
    "focus": ("专注", "focused"),
}
_GOAL_SHIFT = re.compile(
    r"(?:但是?|不过)\s*(?=我?(?:需要|想|要|希望))|"
    r"\bbut\s+(?=(?:i\s+)?(?:need|want|help me)\b)|"
    r"然后|接着|随后|最后|\bthen\b|再",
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
    r"(?:(?:不|不想要?|不要|不需要|不用|不一定要|不是|没有|(?<!特)别|避免)"
    r"(?:再?让[我人]|听|来|放)?(?:太|再|很|更|犯)?|"
    r"(?<![a-z])(?:not|no|without|avoid|don['’]t|doesn['’]t)"
    r"(?:\s+(?:want|need|have)(?:\s+it)?)?(?:\s+(?:to|for))?(?:\s+(?:be|make me|feel|feeling))?"
    r"(?:\s+(?:too|very|necessarily))?)\s*\Z",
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
_NUMBER = (
    r"(?<![\d./])(?:\d{1,9}(?:/\d{1,9})?|\d{0,9}\.\d{1,9})|"
    r"[一二两三四五六七八九]百[零一二两三四五六七八九十]*|[零一二两三四五六七八九十]+|"
    rf"(?<![a-z])(?:{_NUMBER_WORDS})(?:[- ](?:{_NUMBER_WORDS}))?(?![a-z])"
)
_MINUTE = r"分钟|分(?!贝|数|之)|(?:minutes?|mins?|m)(?![a-z])"
_HOUR = r"小时|钟头|(?:hours?|hrs?|h)(?![a-z])"
_TIME = re.compile(
    r"(?P<quarters>[一两二三])刻钟|(?P<three_quarters>四分之三小时|\bthree quarters of an hour(?![a-z]))|"
    r"(?P<quarter>四分之一小时|(?<![a-z])(?:a )?quarter(?: of)? (?:an? )?hour(?![a-z]))|"
    r"(?P<half>半个?(?:小时|钟头)|(?<![a-z])(?:a )?half(?: an?)?[ -]hour(?![a-z]))|"
    rf"(?P<number>{_NUMBER})[\s-]*(?:"
    rf"(?P<hours>个?(?P<extra_half>半\s*|and[ -]a[ -]half[ -])?(?:{_HOUR}))|(?:{_MINUTE}))"
)
_HOUR_TAIL = re.compile(
    rf"\s*(?:and\s+)?(?:半|a half(?![a-z])|(?P<minutes>{_NUMBER})[\s-]*(?:{_MINUTE}))"
)
# Keep 继续 attached so negation covers both. A bare 保持 can refer to the
# listener before a duration or pause, but not in e.g. 保持这样的音量.
_MAINTAIN_STATE = re.compile(
    r"(?:继续)?(?:保持|维持)(?:现状|(?:现在的?|当前的?|这个|这种|这样的)?状态|"
    rf"(?:(?:现在)?这样|下去|住)?(?=\s*(?:$|[，,。.;；!?！？]|就好|一会儿?|{_TIME.pattern})))|"
    r"\b(?:keep me there|(?:stay|keep it|keep me) (?:this|that) way|stay like this|"
    r"(?:maintain|keep me in|stay in) (?:this|that|my current|the current) state)\b",
    re.IGNORECASE,
)


def parse_request(prompt: str) -> SessionRequest:
    """Parse a user prompt into a state-transition request."""

    duration_sec, time_mode = parse_timing(prompt)
    source_state, target_state = _infer_transition(prompt)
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


def _time_minutes(number: str, scale: int) -> int:
    """Convert one quantity to the whole minutes used in request and history data."""

    if number[0].isdecimal() or number.startswith("."):
        try:
            return round(Fraction(number) * scale)
        except ZeroDivisionError:
            return 0
    value = parse_english_number(number) if number.isascii() else parse_chinese_number(number)
    return (value or 0) * scale


def parse_timing(prompt: str) -> tuple[int, TimeMode]:
    """Distinguish a listening duration from a deadline attached to a time phrase."""

    text = prompt.lower()
    for match in _TIME.finditer(text):
        end = match.end()
        if match["quarters"]:
            minutes = 15 * CHINESE_DIGITS[match["quarters"]]
        elif match["three_quarters"]:
            minutes = 45
        elif match["quarter"]:
            minutes = 15
        elif match["half"]:
            minutes = 30
        elif match["hours"]:
            minutes = _time_minutes(match["number"], 60)
            # Consume the whole expression before checking for a deadline suffix.
            if match["extra_half"]:
                minutes += 30
            elif tail := _HOUR_TAIL.match(text, end):
                minutes += _time_minutes(tail["minutes"], 1) if tail["minutes"] else 30
                end = tail.end()
        else:
            minutes = _time_minutes(match["number"], 1)
        if not minutes:
            continue
        before, after = text[:match.start()].rstrip(), text[end:].lstrip()
        deadline = re.search(r"\b(?:in|within|after)$", before) or re.match(r"[之以]?[后内]|later\b", after)
        stop = re.search(r"\b(?:stop|end)(?: playing)? (?:in|after)$", before) or re.match(
            r"[之以]?后\s*(?:停|结束)", after
        )
        return minutes * 60, "arrival" if deadline and not stop else "duration"
    return DEFAULT_DURATION_SEC, "default"


def _transition_parts(prompt: str) -> tuple[str, str]:
    """Separate an explicit starting description from the rest of the request."""

    if transition := _TRANSITION.match(prompt):
        return transition[1] or transition[2], prompt[transition.end():]
    current = _CURRENT.search(prompt)
    if not current:
        return "", prompt
    end = len(prompt)
    for boundary in _GOAL_START.finditer(prompt, current.end()):
        if not _NEGATED.search(prompt, 0, boundary.start()):
            end = boundary.start()
            break
    return prompt[current.start():end], prompt[:current.start()] + " " + prompt[end:]


def _infer_transition(prompt: str) -> tuple[str, str]:
    context, goal = _transition_parts(prompt)
    current = _matching_state(context, _CURRENT_STATES) if context else None
    source = _matching_state(context, SOURCE_STATE_KEYWORDS) or current
    source = source or _matching_state(goal, SOURCE_STATE_KEYWORDS) or "unspecified"
    # Keep an activity as the fallback ("I'm studying, quiet music"), but
    # don't turn an explicit feeling ("I'm alert") into a request for more.
    target = _goal_state(goal, source)
    if not target and source in _CURRENT_STATES and _MAINTAIN_STATE.search(prompt):
        # Don't let the activity fallback reinstate a rejected current state.
        return source, source if _has_cue(prompt, _MAINTAIN_STATE) else "steady"
    if not target and context:
        if current and _FEELING.search(context):
            context = _keyword_pattern(_CURRENT_STATES[current]).sub(" ", context)
        elif current:
            source = _matching_state(prompt, SOURCE_STATE_KEYWORDS) or "unspecified"
        target = _goal_state(context, source)
    return source, target or "steady"


def _matching_state(text: str, states: dict[str, tuple[str, ...]]) -> str | None:
    return next((state for state, keywords in states.items() if contains_any(text, keywords)), None)


def infer_source_state(prompt: str) -> str:
    """Infer the user's starting state from the prompt."""

    return _infer_transition(prompt)[0]


def infer_target_state(prompt: str) -> str:
    """Infer the user's target state from the prompt."""

    return _infer_transition(prompt)[1]


def _goal_clauses(prompt: str) -> list[str]:
    """Split revisions and explicit sequences without detaching a negation."""

    clauses = []
    start = 0
    first = prompt.find("先")
    for boundary in _GOAL_SHIFT.finditer(prompt):
        if boundary[0] == "再":
            # Bare 再 can mean "again" (想再睡), not "then" (先放松再专注).
            before = prompt[start:boundary.start()].rstrip()
            ordered = 0 <= first < boundary.start() or before.endswith(("，", ",", "之后"))
            if not ordered or _NEGATED.search(before):
                continue
        clauses.append(prompt[start:boundary.start()])
        start = boundary.end()
    clauses.append(prompt[start:])
    return clauses


def _goal_state(prompt: str, source_state: str) -> str | None:
    # A description of the current state isn't a request to sleep.
    prompt = _SLEEP_CONTEXT.sub(" ", prompt)
    # Prefer the last goal, but keep the original if the user only adds a constraint.
    for clause in reversed(_goal_clauses(prompt)):
        if contains_any(clause, ("lift",)) and "lift my mood" not in clause.lower() and source_state != "low":
            return "energized"
        for state in ("energized", "calm", "steady", "focus", "uplift"):
            if contains_any(clause, TARGET_STATE_KEYWORDS[state]):
                return state
    return None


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

    if "百" in value:
        hundreds, _, rest = value.partition("百")
        return CHINESE_DIGITS[hundreds] * 100 + parse_chinese_number(rest.lstrip("零"))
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

    phases = _goal_phases(request)
    if request.target_state != "uplift" and "gentle_uplift" in request_constraints(request):
        # A secondary mood cue shifts valence, not the goal's energy or timing.
        phases = [replace(p, target_valence=min(1.0, p.target_valence + 0.08)) for p in phases]
    return phases


def _goal_phases(request: SessionRequest) -> list[SessionPhase]:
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
