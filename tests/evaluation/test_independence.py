"""HSIC normalizado entre os codigos: a traducao do CKA oficial e o estudo."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from gefx.evaluation.independence import (
    PAIRS,
    center_gram,
    cka,
    gram_linear,
    gram_rbf,
    independence,
    independence_study,
    nhsic,
)


def _frame(n_contents=6, n_levels=3, n_arms=4):
    rows = [{"content_id": f"c{c}", "drive_level": level, "arm": f"a{arm}"}
            for c, level, arm in itertools.product(range(n_contents), range(n_levels),
                                                   range(n_arms))]
    return pd.DataFrame(rows)


def test_cka_is_the_textbook_normalized_hsic():
    """tr(KHLH) / sqrt(tr(KHKH) tr(LHLH)), com H = I - 11'/n escrito por extenso:
    confere a centralizacao do notebook contra a definicao de Gretton et al."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(30, 4)), rng.normal(size=(30, 3))
    x[:, 0] += y[:, 0]
    k, l = gram_rbf(x), gram_rbf(y)
    h = np.eye(30) - 1.0 / 30
    hsic = lambda a, b: np.trace(a @ h @ b @ h)
    assert cka(k, l) == pytest.approx(hsic(k, l) / np.sqrt(hsic(k, k) * hsic(l, l)), rel=1e-10)


def test_linear_cka_matches_the_feature_space_form():
    """O `feature_space_linear_cka` do mesmo notebook: ||Y'X||^2 / (||X'X|| ||Y'Y||)
    com as colunas centradas."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 2))
    xc, yc = x - x.mean(0), y - y.mean(0)
    expected = (np.linalg.norm(xc.T @ yc) ** 2
                / (np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc)))
    assert cka(gram_linear(x), gram_linear(y)) == pytest.approx(expected, rel=1e-10)


def test_the_rbf_bandwidth_is_the_median_squared_distance():
    x = np.random.default_rng(2).normal(size=(12, 3))
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    assert gram_rbf(x) == pytest.approx(np.exp(-d2 / (2 * np.median(d2))))


def test_centering_zeroes_rows_and_columns_and_refuses_asymmetry():
    gram = gram_rbf(np.random.default_rng(3).normal(size=(10, 2)))
    centered = center_gram(gram)
    assert np.abs(centered.sum(0)).max() < 1e-10
    with pytest.raises(ValueError, match="symmetric"):
        center_gram(np.arange(9.0).reshape(3, 3))


def test_dependent_codes_score_high_and_independent_ones_at_the_null():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 3))
    dependente = nhsic(x, np.tanh(x[:, :2]) + 0.05 * rng.normal(size=(200, 2)))
    independente = nhsic(x, rng.normal(size=(200, 2)))
    assert dependente["nhsic"] > 0.5 > dependente["nulo"] * 10
    assert independente["nhsic"] < 0.05
    assert independente["nhsic"] == pytest.approx(independente["nulo"], abs=0.02)


def test_the_measure_ignores_the_scale_of_the_code():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    assert nhsic(x, y)["nhsic"] == pytest.approx(nhsic(x * 40.0, y)["nhsic"], rel=1e-9)


def test_a_label_side_uses_the_equality_kernel():
    frame = _frame()
    labels = frame["content_id"].to_numpy()
    # O one-hot do rotulo: o RBF entre linhas so assume dois valores, uma funcao
    # afim do kernel de igualdade, e o CKA nao ve funcao afim.
    codes = pd.get_dummies(labels).to_numpy(dtype=float)
    assert nhsic(codes, labels)["nhsic"] == pytest.approx(1.0)


def test_independence_skips_pairs_whose_side_is_missing():
    """Uma execucao de uma cabeca so tem `z_e`: sobram os pares contra o trecho e o pedal."""
    frame = _frame()
    z_e = np.random.default_rng(6).normal(size=(len(frame), 4))
    rows = independence({"z_e": z_e}, frame, permutations=1)
    assert [(r["x"], r["y"]) for r in rows] == [("z_e", "content_id"), ("z_e", "arm")]
    two = independence({"z_e": z_e, "z_c": z_e[:, :2]}, frame, permutations=1)
    assert [(r["x"], r["y"]) for r in two] == list(PAIRS)


def test_within_level_is_the_mean_of_the_per_level_values():
    frame = _frame()
    rng = np.random.default_rng(7)
    z_e, z_c = rng.normal(size=(len(frame), 3)), rng.normal(size=(len(frame), 2))
    row = independence({"z_e": z_e, "z_c": z_c}, frame, permutations=0)[0]
    per_level = [nhsic(z_e[m], z_c[m], permutations=0)["nhsic"]
                 for m in (frame["drive_level"].to_numpy() == level for level in range(3))]
    assert row["within"] == "drive_level"
    assert row["nhsic"] == pytest.approx(np.mean(per_level))


def test_a_level_shared_by_both_codes_hides_from_the_within_level_reading():
    """Duas cabecas que so concordam no nivel sao dependentes no catalogo todo e
    independentes dentro de cada nivel: o par que interessa e o de dentro."""
    frame = _frame()
    rng = np.random.default_rng(8)
    level = frame["drive_level"].to_numpy(dtype=float)[:, None]
    z_e = np.hstack([level * 5, rng.normal(size=(len(frame), 2))])
    z_c = np.hstack([level * 5, rng.normal(size=(len(frame), 2))])
    inside = independence({"z_e": z_e, "z_c": z_c}, frame, permutations=1)[0]
    overall = independence({"z_e": z_e, "z_c": z_c}, frame, within=None, permutations=1)[0]
    assert overall["nhsic"] > 0.5 > inside["nhsic"]


def test_codes_and_rows_of_different_lengths_are_refused():
    with pytest.raises(ValueError, match="linhas"):
        independence({"z_e": np.zeros((3, 2))}, _frame())


def test_the_study_refuses_a_directory_without_runs(tmp_path):
    with pytest.raises(FileNotFoundError, match="run.json"):
        independence_study(tmp_path, tmp_path)


def test_the_study_reads_z_c_only_from_two_head_runs(tmp_path, monkeypatch):
    from gefx.evaluation import probes

    frame = _frame()
    rng = np.random.default_rng(9)
    for nome in ("duas", "uma"):
        (tmp_path / nome).mkdir()
        (tmp_path / nome / "run.json").write_text("{}", encoding="utf-8")
    pedidos = []

    def fake(run_dir, *args, code="z_e", **kwargs):
        pedidos.append((run_dir.name, code))
        dim = 4 if run_dir.name == "duas" else 0
        manifest = {"config": {"technique": "supcon", "architecture": {"content_dim": dim}}}
        return manifest, frame, rng.normal(size=(len(frame), 3))

    monkeypatch.setattr(probes, "embed_run", fake)
    table = independence_study(tmp_path, tmp_path, permutations=1)
    assert pedidos == [("duas", "z_e"), ("duas", "z_c"), ("uma", "z_e")]
    assert len(table[table["run"] == "duas"]) == 2 * len(PAIRS)
    assert len(table[table["run"] == "uma"]) == 2 * 2
    assert set(table["within"]) == {"drive_level", ""}


def test_within_only_drops_the_whole_catalog_row(tmp_path, monkeypatch):
    from gefx.evaluation import probes

    frame = _frame()
    (tmp_path / "uma").mkdir()
    (tmp_path / "uma" / "run.json").write_text("{}", encoding="utf-8")

    def fake(run_dir, *args, code="z_e", **kwargs):
        manifest = {"config": {"technique": "supcon", "architecture": {}}}
        return manifest, frame, np.random.default_rng(3).normal(size=(len(frame), 3))

    monkeypatch.setattr(probes, "embed_run", fake)
    completa = independence_study(tmp_path, tmp_path, permutations=1)
    dentro = independence_study(tmp_path, tmp_path, permutations=1, within_only=True)
    assert set(dentro["within"]) == {"drive_level"}
    pd.testing.assert_frame_equal(
        dentro, completa[completa["within"] == "drive_level"].reset_index(drop=True))
