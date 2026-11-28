from tonguetied.gates import gate1, gate2


def test_gate1_needs_a_gap() -> None:
    small = {"groups": {"all": {"n": 405}, "hi-Latn/call": {"strict": 0.60}, "kind:clarify": {"strict": 0.30}}}
    api = {"groups": {"all": {"n": 405}, "hi-Latn/call": {"strict": 0.75}, "kind:clarify": {"strict": 0.40}}}
    assert gate1(small, api)["go"]
    api["groups"]["hi-Latn/call"]["strict"] = 0.62
    assert not gate1(small, api)["go"]
    api["groups"]["kind:clarify"]["strict"] = 0.55
    assert gate1(small, api)["go"]


def test_gate2_needs_half_the_gap_and_english_kept() -> None:
    base = {"groups": {"lang:hi-Latn": {"strict": 0.50}, "lang:en": {"strict": 0.80}}}
    api = {"groups": {"lang:hi-Latn": {"strict": 0.80}, "lang:en": {"strict": 0.90}}}
    trained = {"groups": {"lang:hi-Latn": {"strict": 0.70, "strict_ci95": (0.62, 0.77)}, "lang:en": {"strict": 0.79}}}
    assert gate2(base, trained, api)["go"]
    trained["groups"]["lang:en"]["strict"] = 0.70
    assert not gate2(base, trained, api)["go"]
