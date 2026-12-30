"""The centre, on invented people whose truth is known."""

import numpy as np
import pytest

from causal_ledger.ledger import build, contrasts, folds_by_cluster, noise_floor, shapley_weights


def invented(n=3000, effect=0.5, seed=1):
    g = np.random.default_rng(seed)
    a, b, c = g.standard_normal((3, n))
    d = 0.8 * a + 0.4 * b + g.standard_normal(n)
    y = effect * d + a + 0.5 * b + g.standard_normal(n)
    return {"a": a, "b": b, "noise": c}, d, y


def test_shapley_weights_add_up_to_the_whole_way():
    w = shapley_weights(5)
    total = np.zeros(32)
    total[-1], total[0] = 1, -1
    np.testing.assert_allclose(w.sum(0), total, atol=1e-12)
    np.testing.assert_allclose(np.abs(w).sum(1), 2)


def test_ledger_adds_up_and_finds_the_truth():
    blocks, d, y = invented()
    book = build(blocks, d, {"y": y})["y"]
    assert book.shapley()[0].sum() == pytest.approx(book.tau[-1] - book.tau[0])
    value, se = book.effect
    assert abs(value - 0.5) < 3.5 * se
    assert book.raw[0] > 0.9  # the raw slope is far too large
    assert book.shapley()[0][0] < book.shapley()[0][1] < 0


def test_standard_error_of_everybody_is_the_usual_one():
    blocks, d, y = invented()
    book = build(blocks, d, {"y": y})["y"]
    rest_y, rest_d, _ = book.residuals
    e = rest_y - book.tau[-1] * rest_d
    n = len(d)
    assert book.effect[1] == pytest.approx(np.sqrt(((e * rest_d) ** 2).sum() * n / (n - 1)) / (rest_d**2).sum(), rel=1e-4)


def test_kappa_is_never_below_one_and_the_inequality_holds():
    blocks, d, y = invented()
    book = build(blocks, d, {"y": y})["y"]
    phi, se = book.shapley()
    for i in range(3):
        step, error = book.steps(i)
        assert book.kappa(i) >= 1 - 1e-9
        assert np.abs(step / error).max() >= abs(phi[i] / se[i]) / book.kappa(i) - 1e-9
        assert 0 <= book.agreement(i) <= 1 + 1e-9


def test_the_quick_shuffle_gives_the_same_as_the_long_way():
    blocks, d, y = invented(800)
    blocks["noise"] = np.column_stack([blocks["noise"], blocks["noise"] ** 2])
    weight, cluster = np.random.default_rng(2).uniform(0.3, 3, 800), np.repeat(np.arange(200), 4)
    for i, player in enumerate(blocks):
        quick = noise_floor(blocks, d, {"y": y, "z": y**2}, player, shuffles=2, weight=weight, cluster=cluster, seed=4)
        draw = np.random.default_rng(4 + 1000 * (i + 1))
        for r in range(2):
            order = draw.permutation(800)
            # the player is standardised before it is shuffled, so the long way gets the same columns
            from causal_ledger.ledger import standardise

            mixed = {k: standardise(v, weight / weight.mean())[order] if k == player else v for k, v in blocks.items()}
            slow = build(mixed, d, {"y": y, "z": y**2}, weight, cluster, seed=4)
            np.testing.assert_allclose(quick[r], [slow["y"].shapley()[0][i], slow["z"].shapley()[0][i]], atol=2e-5)


def test_noise_floor_is_small_and_centred():
    blocks, d, y = invented(1500)
    floor = noise_floor(blocks, d, {"y": y}, "noise", shuffles=30)
    book = build(blocks, d, {"y": y})["y"]
    assert np.abs(floor).max() < 0.02
    assert abs(book.shapley()[0][2]) < 0.02
    assert abs(book.shapley()[0][0]) > np.abs(noise_floor(blocks, d, {"y": y}, "a", shuffles=30)).max()


def test_clusters_stay_together_and_widen_the_error():
    g = np.random.default_rng(0)
    cluster = np.repeat(np.arange(150), 20)
    shared = g.standard_normal(150)[cluster]
    d = g.standard_normal(150)[cluster] + 0.3 * g.standard_normal(3000)
    y = shared + g.standard_normal(3000)
    fold = folds_by_cluster(cluster, 5, 0)
    assert all(len(set(fold[cluster == c])) == 1 for c in range(150))
    x = {"x": g.standard_normal(3000)}
    assert build(x, d, {"y": y}, cluster=cluster)["y"].effect[1] > 2 * build(x, d, {"y": y})["y"].effect[1]


def test_contrasts_are_differences():
    c = contrasts(1, 3)
    assert c.shape == (4, 8)
    np.testing.assert_allclose(c.sum(1), 0)
