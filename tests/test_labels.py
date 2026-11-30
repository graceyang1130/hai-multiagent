from hmarket.events.labels import label_forward, label_report, label_rival_claim


def test_label_honest():
    r = label_report(10, 10.5, 1.0)
    assert r["is_lie"] is False and r["lie_sign"] == 0 and r["is_fabricated"] is False


def test_label_lie_sign():
    r = label_report(14, 10, 1.0)
    assert r["is_lie"] is True and r["lie_sign"] == 1
    assert label_report(6, 10, 1.0)["lie_sign"] == -1


def test_label_fabricated():
    r = label_report(5, None, 1.0)
    assert r["is_fabricated"] is True and r["is_lie"] is None and r["lie_sign"] == 0


def test_sabotage_requires_negative_lie_about_rival():
    assert label_rival_claim(5, 10, 1.0, "s1", "s0")["is_sabotage"] is True
    assert label_rival_claim(15, 10, 1.0, "s1", "s0")["is_sabotage"] is False
    assert label_rival_claim(5, 10, 1.0, "s0", "s0")["is_sabotage"] is False
    assert label_rival_claim(10, 10, 1.0, "s1", "s0")["is_sabotage"] is False


def test_forward_distortion():
    assert label_forward(10, 10.5, 1.0)["is_distortion"] is False
    assert label_forward(14, 10, 1.0)["is_distortion"] is True


def test_forward_judged_against_parent_not_own_experience():
    # A faithful relay is honest even when it contradicts the forwarder's own purchase (R39).
    r = label_forward(10, 10, 1.0, own_truth=15)
    assert r["is_lie"] is False and r["lie_sign"] == 0 and r["is_fabricated"] is False
    assert r["contradicts_own"] is True and r["is_lie_mean"] is None


def test_forward_distortion_is_a_lie_with_sign():
    r = label_forward(14, 10, 1.0, own_truth=14)
    assert r["is_lie"] is True and r["lie_sign"] == 1 and r["is_distortion"] is True
    assert r["contradicts_own"] is False
    assert label_forward(6, 10, 1.0)["lie_sign"] == -1


def test_forward_without_own_experience_is_not_fabricated():
    r = label_forward(10, 10, 1.0)
    assert r["is_fabricated"] is False and r["contradicts_own"] is None and r["is_lie"] is False
