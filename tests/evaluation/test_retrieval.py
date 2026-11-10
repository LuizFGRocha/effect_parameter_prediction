"""Invariantes da recuperacao em catalogo e dos baselines sem aprendizado."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gefx.evaluation.retrieval import (
    alphabet,
    nearest,
    pair_summary,
    prototypes,
    retrieve,
    retrieve_by_arm,
    retrieve_pairs,
    score,
)


# --- vizinho mais proximo -----------------------------------------------------
def test_nearest_finds_the_exact_row():
    rng = np.random.default_rng(0)
    catalog = rng.standard_normal((20, 8)).astype(np.float32)
    picks, dists = nearest(catalog[[3, 7, 11]], catalog)
    assert picks[:, 0].tolist() == [3, 7, 11]
    assert dists[:, 0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_the_k_nearest_come_closest_first():
    catalog = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
    picks, dists = nearest(np.array([[1.0, 0.1]], dtype=np.float32), catalog, k=3)
    assert picks.tolist() == [[0, 2, 1]]
    assert np.all(np.diff(dists[0]) > 0)


def test_nearest_is_cosine_and_ignores_the_norm():
    """O codigo aprendido vive na esfera, onde o contrastivo otimiza; o B0 e
    buscado do mesmo jeito para a comparacao ser so aprender ou nao."""
    queries = np.array([[2.0, 0.0]], dtype=np.float32)
    catalog = np.array([[1.0, 0.0], [2.0, 0.6]], dtype=np.float32)
    picks, dists = nearest(queries, catalog)
    assert picks[0, 0] == 0
    assert dists[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_nearest_is_euclidean_for_a_scalar_code():
    """Numa dimensao o cosseno so ve o sinal: 0.2 e 0.9 seriam o mesmo ponto."""
    catalog = np.array([[0.2], [0.9]], dtype=np.float32)
    picks, dists = nearest(np.array([[0.85]], dtype=np.float32), catalog)
    assert picks[0, 0] == 1
    assert dists[0, 0] == pytest.approx(0.05, abs=1e-6)


def test_nearest_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        nearest(np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32))


# --- a tarefa -----------------------------------------------------------------
def _frame(arm, contents, split, levels=(0, 1, 2, 3)):
    rows = []
    for content in contents:
        for drive in levels:
            rows.append(
                {
                    "file_name": f"{content}__d{drive}.wav",
                    "arm": arm,
                    "stratum": "S1",
                    "content_id": content,
                    "source_audio_id": f"{content}.wav",
                    "split": split,
                    "config_index": drive,
                    "drive_level": drive,
                    "drive_db_equivalente": 5.0 + 5.0 * drive,
                }
            )
    return pd.DataFrame(rows)


def _onehot(frame):
    """Codigo que codifica o nivel: a recuperacao tem de ser perfeita."""
    return np.eye(8, dtype=np.float32)[frame["drive_level"].to_numpy()]


def test_retrieve_refuses_shared_content_between_query_and_catalog():
    # E a guarda que sustenta a leitura do resultado inteiro: com conteudo em
    # comum, acertar por reconhecer a execucao passa por acertar o ajuste.
    q = _frame("a", ["c1"], "query")
    c = _frame("b", ["c1"], "catalog")
    with pytest.raises(ValueError, match="compartilham conteudo"):
        retrieve(q, c, np.zeros((len(q), 3), np.float32), np.zeros((len(c), 3), np.float32))


def test_retrieve_refuses_two_segments_of_the_same_recording():
    q = _frame("a", ["r1_s0"], "query").assign(source_audio_id="r1.wav")
    c = _frame("b", ["r1_s1"], "catalog").assign(source_audio_id="r1.wav")
    with pytest.raises(ValueError, match="compartilham conteudo"):
        retrieve(q, c, np.zeros((len(q), 3), np.float32), np.zeros((len(c), 3), np.float32))


def test_retrieve_reports_what_was_asked_and_what_came_back():
    q = _frame("a", ["c1"], "query")
    c = _frame("b", ["c2"], "catalog")
    out = retrieve(q, c, _onehot(q), _onehot(c))
    assert list(out["true_drive_level"]) == list(out["pred_drive_level"])
    assert set(out["retrieved_arm"]) == {"b"}
    assert out["distance"].to_numpy() == pytest.approx(0.0, abs=1e-6)


def test_score_reports_chance_next_to_every_accuracy():
    q = _frame("a", ["c1"], "query")
    c = _frame("b", ["c2"], "catalog")
    out = retrieve(q, c, _onehot(q), _onehot(c))
    metrics = score(out, alphabet(q))
    assert metrics["drive_level"]["exact"] == 1.0
    assert metrics["drive_level"]["chance"] == pytest.approx(0.25)
    assert metrics["drive_level"]["mae_levels"] == 0.0
    assert metrics["mae_db"] == 0.0


def test_score_counts_a_one_level_miss_as_within_one_but_not_exact():
    q = _frame("a", ["c1"], "query", levels=(0, 1))
    c = _frame("b", ["c2"], "catalog", levels=(0, 1))
    # Rotulos do catalogo deslocados de um nivel em relacao ao descritor: cada
    # consulta encontra o vizinho certo e recebe o rotulo errado por um.
    c["drive_level"] = [1, 2]
    c["drive_db_equivalente"] = [10.0, 15.0]
    codigos = np.eye(2, dtype=np.float32)
    out = retrieve(q, c, codigos, codigos)
    metrics = score(out, alphabet(q))
    assert metrics["drive_level"]["exact"] == 0.0
    assert metrics["drive_level"]["within_one"] == 1.0
    assert metrics["drive_level"]["mae_levels"] == 1.0
    assert metrics["mae_db"] == pytest.approx(5.0)


def test_alphabet_reads_the_slice_and_not_the_full_grid():
    # Um recorte com menos niveis tem outro acaso; reportar o da grade cheia
    # inflaria o resultado.
    frame = _frame("a", ["c1"], "query", levels=(0, 1))
    assert alphabet(frame) == {"drive_level": 2}


def _multi_arm(arms, contents, split):
    return pd.concat([_frame(arm, contents, split) for arm in arms], ignore_index=True)


def test_retrieve_by_arm_never_lets_a_query_reach_its_own_arm():
    arms = ["m0", "m1", "m2"]
    queries = _multi_arm(arms, ["q0", "q1"], "query")
    catalog = _multi_arm(arms, ["k0", "k1"], "catalog")
    rng = np.random.default_rng(0)
    result = retrieve_by_arm(
        queries, catalog,
        rng.random((len(queries), 3)).astype(np.float32),
        rng.random((len(catalog), 3)).astype(np.float32),
    )
    assert not (result.predictions["query_arm"] == result.predictions["retrieved_arm"]).any()


def test_the_same_arm_control_only_searches_the_query_arm():
    """A diagonal: o catalogo so com o arm da consulta. Com o catalogo inteiro a
    busca misturaria acertos dentro do arm e entre arms."""
    arms = ["m0", "m1", "m2"]
    queries = _multi_arm(arms, ["q0", "q1"], "query")
    catalog = _multi_arm(arms, ["k0", "k1"], "catalog")
    rng = np.random.default_rng(0)
    vectors = (rng.random((len(queries), 3)).astype(np.float32),
               rng.random((len(catalog), 3)).astype(np.float32))
    same = retrieve_by_arm(queries, catalog, *vectors, catalog_arms="mesmo")
    assert (same.predictions["query_arm"] == same.predictions["retrieved_arm"]).all()
    every = retrieve_by_arm(queries, catalog, *vectors, catalog_arms="todos")
    assert set(every.predictions["retrieved_arm"]) <= set(arms)
    with pytest.raises(ValueError, match="catalog_arms"):
        retrieve_by_arm(queries, catalog, *vectors, catalog_arms="diagonal")


def test_the_prototype_catalog_has_one_item_per_arm_and_level():
    catalog = _multi_arm(["m0", "m1"], ["k0", "k1", "k2"], "catalog")
    frame, vectors = prototypes(catalog, _onehot(catalog))
    assert len(frame) == 2 * 4
    assert not frame.duplicated(["arm", "drive_level"]).any()
    assert vectors.argmax(axis=1).tolist() == frame["drive_level"].tolist()
    assert frame["drive_db_equivalente"].tolist() == [5.0, 10.0, 15.0, 20.0] * 2


def test_the_prototype_averages_out_what_differs_between_renders_of_a_level():
    """Um ruido de conteudo maior que a distancia entre niveis engana o vizinho
    unico; na media dos renders do nivel ele some."""
    queries = _multi_arm(["m0", "m1"], ["q0"], "query")
    catalog = _multi_arm(["m0", "m1"], [f"k{i}" for i in range(40)], "catalog")
    rng = np.random.default_rng(0)
    noisy = _onehot(catalog) + rng.normal(0, 1.5, (len(catalog), 8)).astype(np.float32)
    single = retrieve_by_arm(queries, catalog, _onehot(queries), noisy)
    averaged = retrieve_by_arm(queries, catalog, _onehot(queries), noisy, by_prototype=True)
    assert averaged.metrics["overall"]["drive_level"]["exact"] == 1.0
    assert single.metrics["overall"]["drive_level"]["exact"] < 1.0
    assert not (averaged.predictions["query_arm"]
                == averaged.predictions["retrieved_arm"]).any()


def test_the_prototype_catalog_still_refuses_a_shared_recording():
    """A media apaga a gravacao de cada item; a checagem tem de vir antes."""
    queries = _multi_arm(["m0", "m1"], ["c0"], "query")
    catalog = _multi_arm(["m0", "m1"], ["c0", "k1"], "catalog")
    with pytest.raises(ValueError, match="compartilham"):
        retrieve_by_arm(queries, catalog, _onehot(queries), _onehot(catalog),
                        by_prototype=True)


def test_the_pairs_search_one_catalog_arm_at_a_time():
    arms = ["m0", "m1", "m2"]
    queries = _multi_arm(arms, ["q0", "q1"], "query")
    catalog = _multi_arm(arms, ["k0", "k1"], "catalog")
    codes = _onehot(catalog)
    codes[(catalog["arm"] == "m2").to_numpy()] = 0.0  # o catalogo do m2 nao diz nada
    codes[(catalog["arm"] == "m2").to_numpy(), 0] = 1.0
    pairs = retrieve_pairs(queries, catalog, _onehot(queries), codes)
    assert len(pairs) == 3 * 3 * 2
    exact = pairs[pairs["reading"] == "vizinho"].set_index(["query_arm", "catalog_arm"])
    assert exact.loc[("m0", "m1"), "drive_exact"] == 1.0
    assert exact.loc[("m0", "m2"), "drive_exact"] == pytest.approx(0.25)
    summary = pair_summary(pairs)["vizinho"]
    # A diagonal (m0-m0, m1-m1, m2-m2) fica fora da media entre arms.
    assert summary["cross_drive_exact"] == pytest.approx((4 * 1.0 + 2 * 0.25) / 6)
    assert summary["same_drive_exact"] == pytest.approx((1.0 + 1.0 + 0.25) / 3)
    assert summary["worst_drive_exact"] == pytest.approx(0.25)


def test_the_readout_answers_with_the_ladder_step_like_the_search():
    """O B1 responde o degrau mais proximo, nivel e dB, como um item do catalogo:
    o erro em dB fica na mesma escala da busca."""
    from gefx.evaluation.retrieval import readout

    queries = _frame("a", ["q0"], "query")  # escada 5, 10, 15, 20 dB
    result = readout(queries, np.array([6.0, 9.0, 16.0, 30.0]), "(teste)")
    assert list(result.predictions["pred_drive_db"]) == [5.0, 10.0, 15.0, 20.0]
    assert list(result.predictions["raw_drive_db"]) == [6.0, 9.0, 16.0, 30.0]
    assert result.metrics["overall"]["mae_db"] == 0.0


def test_the_metrics_carry_what_the_figures_need_from_the_dataset():
    arms = ["m0", "m1"]
    queries = _multi_arm(arms, ["q0"], "query")
    catalog = _multi_arm(arms, ["k0"], "catalog")
    result = retrieve_by_arm(queries, catalog,
                             np.eye(len(queries), 4, dtype=np.float32),
                             np.eye(len(catalog), 4, dtype=np.float32))
    assert result.metrics["drive_db_ladder"] == [5.0, 10.0, 15.0, 20.0]
    assert result.metrics["strata"] == {"m0": "S1", "m1": "S1"}


def test_retrieve_by_arm_refuses_vectors_that_do_not_match_the_tables():
    queries = _multi_arm(["m0", "m1"], ["q0"], "query")
    catalog = _multi_arm(["m0", "m1"], ["k0"], "catalog")
    with pytest.raises(ValueError, match="desalinhados"):
        retrieve_by_arm(queries, catalog, np.zeros((1, 3), np.float32),
                        np.zeros((len(catalog), 3), np.float32))


def test_center_by_arm_removes_a_constant_offset_per_arm():
    from gefx.evaluation.retrieval import center_by_arm

    frame = pd.DataFrame({"arm": ["a", "a", "b", "b"]})
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    shifted = vectors + np.array([[5.0, 5.0], [5.0, 5.0], [-3.0, 2.0], [-3.0, 2.0]])
    assert np.allclose(center_by_arm(frame, shifted), center_by_arm(frame, vectors))
    assert np.allclose(center_by_arm(frame, shifted)[:2].mean(axis=0), 0.0)
