"""O CKA em TensorFlow da perda contra o da medida (`evaluation/independence.py`):
a mesma regua nos dois lados."""
from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from gefx.evaluation import independence as medida  # noqa: E402
from gefx.training import hsic  # noqa: E402


def _codes(seed=0, n=64):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = np.hstack([np.tanh(x[:, :1]), rng.normal(size=(n, 2))])
    return x.astype(np.float32), y.astype(np.float32)


@pytest.mark.parametrize("n", [64, 63])  # mediana com numero par e impar de distancias
def test_the_rbf_gram_matches_the_measurement(n):
    x, _ = _codes(n=n)
    assert hsic.gram_rbf(tf.constant(x)).numpy() == pytest.approx(
        medida.gram_rbf(x.astype(np.float64)), abs=1e-5)


def test_the_loss_cka_matches_the_measurement():
    x, y = _codes()
    perda = hsic.cka(hsic.gram_rbf(tf.constant(x)), hsic.gram_rbf(tf.constant(y))).numpy()
    regua = medida.cka(medida.gram_rbf(x.astype(np.float64)), medida.gram_rbf(y.astype(np.float64)))
    assert perda == pytest.approx(regua, abs=1e-5)


def test_the_label_gram_matches_the_measurement():
    x, _ = _codes()
    arms = np.arange(64) % 8
    perda = hsic.cka(hsic.gram_rbf(tf.constant(x)), hsic.gram_label(tf.constant(arms))).numpy()
    regua = medida.cka(medida.gram_rbf(x.astype(np.float64)), medida.gram_label(arms))
    assert perda == pytest.approx(regua, abs=1e-5)


def test_the_loss_weighs_each_term_and_has_a_finite_gradient():
    x, y = _codes()
    arms = tf.constant((np.arange(64) % 8)[:, None])
    joined = tf.Variable(np.hstack([x, y]))
    so_conteudo = hsic.independence_loss(4, content_weight=2.0)
    so_pedal = hsic.independence_loss(4, arm_weight=3.0)
    ambos = hsic.independence_loss(4, content_weight=2.0, arm_weight=3.0)
    with tf.GradientTape() as tape:
        total = ambos(arms, joined)
    assert float(total) == pytest.approx(float(so_conteudo(arms, joined))
                                         + float(so_pedal(arms, joined)), rel=1e-5)
    assert float(so_conteudo(arms, joined)) == pytest.approx(
        2.0 * medida.cka(medida.gram_rbf(x.astype(np.float64)),
                         medida.gram_rbf(y.astype(np.float64))), abs=1e-4)
    gradient = tape.gradient(total, joined).numpy()
    assert np.isfinite(gradient).all() and np.abs(gradient).sum() > 0
