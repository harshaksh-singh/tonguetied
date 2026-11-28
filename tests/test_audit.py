from tonguetied.audit import contract_violations, matrix
from tonguetied.data.generate import generate


def test_the_reward_meets_its_contract() -> None:
    m = matrix(generate())
    assert contract_violations(m) == []
    # pinned shape: strict pays exactly the oracle and the formatter in full
    assert {p for p, row in m.items() if row["strict"]["all"] == 1.0} == {"oracle", "formatter"}
    assert m["formatter"]["literal_args"]["all"] < 0.6  # the harsh grader's false negatives are visible
