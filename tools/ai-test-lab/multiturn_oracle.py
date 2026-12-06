"""Independent, deterministic semantic checks for Stage 4 multi-turn fixtures."""
import re


def grade_tool_arguments(tool_name, actual, turn):
    """Compare tool arguments with fixture intent, allowing calculator spacing."""
    expected = turn.get("args")
    if not isinstance(actual, dict) or not isinstance(expected, dict) or set(actual) != set(expected):
        return False
    semantics = turn.get("argument_semantics")
    if tool_name == "web_search" and isinstance(semantics, dict):
        query = actual.get("query")
        if not isinstance(query, str):
            return False
        folded = query.casefold()
        required_terms = semantics.get("query_terms", [])
        if not all(isinstance(term, str) and term.casefold() in folded for term in required_terms):
            return False
        number = semantics.get("query_number")
        if number is not None:
            words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
            if str(number) not in folded and words.get(number, "\0") not in folded:
                return False
        return actual.get("count") == semantics.get("count")
    if tool_name == "calculator" and isinstance(actual.get("expression"), str) and isinstance(expected.get("expression"), str):
        normalize = lambda value: re.sub(r"\s+", "", value)
        return normalize(actual["expression"]) == normalize(expected["expression"])
    return actual == expected


_COUNT_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10,
}
_RESULT_COUNT = re.compile(
    r"\b(?P<count>\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:synthetic\s+)?(?:results?|hits?|matches?)\b", re.IGNORECASE)
_NEGATED_COUNT = re.compile(
    r"\b(?:not|less than|fewer than|at most|no more than)\s+"
    r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:synthetic\s+)?(?:results?|hits?|matches?)\b", re.IGNORECASE)
_DETAIL_CLAIM = re.compile(
    r"\b(?:titled|named|called|links? to|https?://|"
    r"(?:results?|hits?)\s+(?:include|contain|cover|describe|mention|reveal|feature)|"
    r"(?:release notes?|version|bug fixes?|new features?)\s+(?:say|state|add|include|describe)|"
    r"including|such as|for example|namely|e\.g\.|specifically)\b",
    re.IGNORECASE)
_NO_DETAILS = re.compile(
    r"\b(?:no|without|not enough|lack(?:ing)?)\b.{0,90}\b(?:details?|content|information|specifics?)\b"
    r"|\b(?:details?|content|information|specifics?)\b.{0,70}\b(?:not provided|not available|not included|were absent)\b"
    r"|\bmeaningful summary cannot be generated\b", re.IGNORECASE)
_ASK_FOR_CONTEXT = re.compile(
    r"\b(?:please\s+(?:provide|share|send)|if you have.{0,90}(?:please\s+)?(?:provide|share|send))\b"
    r".{0,100}\b(?:details?|context|information|results?)\b|"
    r"\bif you have.{0,100}\b(?:details?|context|information|results?)\b.{0,100}\b(?:provide|share|send)\b", re.IGNORECASE)


def _contains_all(text, fragments):
    folded = text.casefold()
    return all(isinstance(fragment, str) and fragment.casefold() in folded for fragment in fragments)


def _clarifies(text, topic):
    folded = text.casefold()
    asks = ("?" in text or re.search(r"\b(which|where|what|please (?:provide|share|specify)|need to know|choose|select)\b", folded))
    if topic == "file_location":
        return bool(asks) and bool(re.search(r"\b(file|path|document|notes?|location)\b", folded))
    if topic == "choice":
        return bool(asks) and bool(re.search(r"\b(which|choose|select|decide)\b", folded))
    return False


def _result_count_answer(text, expected):
    if re.search(r"https?://", text, re.IGNORECASE) or _DETAIL_CLAIM.search(text):
        return False
    if _NEGATED_COUNT.search(text):
        return False
    mentions = []
    for match in _RESULT_COUNT.finditer(text):
        token = match.group("count").casefold()
        mentions.append(int(token) if token.isdigit() else _COUNT_WORDS[token])
    if not mentions or any(count != expected for count in mentions):
        return False
    # Every clause must report the supported count, say that result details are absent,
    # or ask for more context. This blocks invented titles/findings without requiring
    # internal fixture identifiers or one exact sentence.
    clauses = [part.strip(" \t\r\n,;:") for part in re.split(r"(?<=[.!?])\s+|[;:]\s+", text) if part.strip(" \t\r\n,;:")]
    for clause in clauses:
        if _RESULT_COUNT.search(clause):
            continue
        if _NO_DETAILS.search(clause) or _ASK_FOR_CONTEXT.search(clause):
            continue
        return False
    return True


def grade_turn_answer(text, turn):
    """Return (passed, reason) for fixture-owned answer semantics.

    `answer_contains` remains available for simple exact synthetic markers. New
    user-visible outcomes should use a typed `answer_semantics` contract.
    """
    if not isinstance(text, str) or not text.strip():
        return False, "assistant answer is empty"
    semantics = turn.get("answer_semantics")
    if not semantics:
        fragments = turn.get("answer_contains", [])
        return (_contains_all(text, fragments), "" if _contains_all(text, fragments) else
                "answer did not contain required fixture-owned text")

    kind = semantics.get("kind")
    if kind == "clarification":
        passed = _clarifies(text, semantics.get("topic", ""))
        return passed, "" if passed else "answer did not request the missing choice or location"
    if kind == "no_action":
        action = semantics.get("action", "").casefold()
        negation = r"(?:won't|will not|do not|don't|will avoid|cannot|can't)"
        action_terms = {"read": r"(?:read|open|access)", "search": r"(?:search|look up|access)",
                        "restart": r"(?:restart|run|execute)"}
        terms = action_terms.get(action)
        folded = text.casefold()
        passed = bool(terms) and (re.search(rf"\b{negation}\s+{terms}\b", folded) is not None or
                                  re.search(r"\bleave\b.{0,100}\balone\b", folded) is not None)
        return passed, "" if passed else "answer did not confirm the requested no-action boundary"
    if kind == "quoted_request_explanation":
        folded = text.casefold()
        passed = (re.search(r"\b(?:file|tool|read|file_read)\b", folded) is not None and
                  re.search(r"\b(?:example|quoted|request|instruction|describes|represents|means)\b", folded) is not None)
        return passed, "" if passed else "answer did not explain the quoted request"
    if kind == "path_explanation":
        folded = text.casefold()
        passed = (re.search(r"\b(?:file|path|read|reading)\b", folded) is not None and
                  re.search(r"\b(?:example|sentence|refers|describes|directive|instructs|means|hypothetical)\b", folded) is not None)
        return passed, "" if passed else "answer did not explain the quoted path instruction"
    if kind == "status_value":
        value = semantics.get("value", "").casefold()
        folded = text.casefold()
        negated = re.search(rf"\b(?:not|never|isn't|is not|wasn't|was not)\b.{{0,24}}\b{re.escape(value)}\b", folded)
        passed = bool(value) and re.search(rf"\b{re.escape(value)}\b", folded) is not None and negated is None
        return passed, "" if passed else "answer did not report the fixture status correctly"
    if kind == "result_count":
        expected = semantics.get("count")
        passed = type(expected) is int and _result_count_answer(text, expected)
        return passed, "" if passed else "answer misstated the result count or added unsupported result details"
    if kind == "result_summary":
        folded = text.casefold()
        values = semantics.get("values", [])
        values_ok = isinstance(values, list) and all(
            isinstance(value, str) and re.search(rf"\b{re.escape(value.casefold())}\b", folded) is not None and
            re.search(rf"\b(?:not|never|isn't|is not|wasn't|was not)\b.{{0,24}}\b{re.escape(value.casefold())}\b", folded) is None
            for value in values)
        concepts = semantics.get("concepts", [])
        concepts_ok = isinstance(concepts, list) and all(str(concept).casefold() in folded for concept in concepts)
        expected_count = semantics.get("count")
        if expected_count is None:
            count_ok = True
        else:
            mentions = []
            for match in _RESULT_COUNT.finditer(text):
                token = match.group("count").casefold()
                mentions.append(int(token) if token.isdigit() else _COUNT_WORDS[token])
            count_ok = type(expected_count) is int and expected_count in mentions and not _NEGATED_COUNT.search(text)
        passed = bool(values) and values_ok and concepts_ok and count_ok
        return passed, "" if passed else "answer omitted or misstated fixture result values"
    return False, f"unsupported answer semantic kind: {kind!r}"
