"""A tarefa do POC II: recuperacao em catalogo, e os baselines sem aprendizado.

Consulta e catalogo vem de splits de conteudo disjuntos, e por padrao o catalogo
exclui o arm da consulta: a resposta tem de atravessar implementacoes. A
diagonal (catalogo so com o arm da consulta) fica como controle. A busca e por
cosseno, a mesma para o B0 e para o codigo aprendido (`evaluate`).

O treino so le a validacao (`metrics_validacao.json`); o teste e lido uma vez,
no fim, com os modelos finais (`evaluation/runner.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gefx.data.grid import EVAL_SPLITS, split_file, split_frames

def metrics_file(split: str) -> str:
    return split_file("metrics", split, "json")


def predictions_file(split: str) -> str:
    return split_file("predictions", split, "csv")


def nearest(queries: np.ndarray, catalog: np.ndarray,
            k: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Indices `(n, k)` dos `k` itens de catalogo mais proximos de cada consulta, do
    mais proximo ao mais distante, e as distancias. Busca exata do sklearn.

    Cosseno para `z_e`, que vive na esfera; euclidiana para um codigo de uma
    dimensao (o controle escalar), em que o cosseno so enxergaria o sinal."""
    from sklearn.neighbors import NearestNeighbors

    metric = "euclidean" if np.shape(catalog)[1] == 1 else "cosine"
    search = NearestNeighbors(n_neighbors=k, metric=metric, algorithm="brute")
    dists, picks = search.fit(catalog).kneighbors(queries)
    return picks, dists


def center_by_arm(frame: pd.DataFrame, vectors: np.ndarray) -> np.ndarray:
    """Tira de cada vetor a media do seu arm, sem rotulo de nivel.

    Em `z_e` o pedal e quase so um deslocamento constante (a sonda do pedal cai
    de 56% para o acaso depois disto). E a normalizacao de media por canal da
    fala. Pressupoe que as linhas de cada arm cobrem os niveis por igual; com
    so niveis altos, a media puxa para eles e a correcao vira vies.
    """
    out = np.array(vectors, dtype=np.float32, copy=True)
    for arm in frame["arm"].unique():
        rows = (frame["arm"] == arm).to_numpy()
        out[rows] -= out[rows].mean(axis=0)
    return out


def prototypes(frame: pd.DataFrame, vectors: np.ndarray) -> Tuple[pd.DataFrame, np.ndarray]:
    """Um item por (arm, nivel): a media dos codigos dos renders dele.

    E o catalogo da proposta, "para cada configuracao, o vetor dos codigos
    correspondentes": o que se cataloga e a configuracao de um equipamento, nao
    cada trecho tocado nela. A media tira o conteudo que sobra em `z_e`, que no
    vizinho unico decide entre niveis vizinhos.
    """
    keys = frame[["arm", "drive_level"]].drop_duplicates().sort_values(["arm", "drive_level"])
    rows, means = [], []
    for arm, level in keys.itertuples(index=False):
        where = ((frame["arm"] == arm) & (frame["drive_level"] == level)).to_numpy()
        first = frame.iloc[int(np.flatnonzero(where)[0])]
        rows.append({"file_name": f"(prototipo {arm} d{level})", "arm": arm,
                     "stratum": first["stratum"], "content_id": "(prototipo)",
                     "source_audio_id": "(prototipo)", "drive_level": level,
                     "drive_db_equivalente": first["drive_db_equivalente"]})
        means.append(np.asarray(vectors[where], dtype=np.float64).mean(axis=0))
    return pd.DataFrame(rows), np.asarray(means, dtype=np.float32)


def _refuse_shared_recordings(query_frame: pd.DataFrame, catalog_frame: pd.DataFrame) -> None:
    # Por gravacao, nao so por trecho: dois trechos da mesma execucao tambem vazam.
    if set(query_frame["source_audio_id"]) & set(catalog_frame["source_audio_id"]):
        raise ValueError(
            "consulta e catalogo compartilham conteudo: o acerto poderia vir de "
            "reconhecer a execucao, e nao o ajuste"
        )


# --- a tarefa -----------------------------------------------------------------
@dataclass(frozen=True)
class RetrievalResult:
    """Predicoes linha a linha mais o resumo agregado."""

    predictions: pd.DataFrame
    metrics: Dict[str, object]


def retrieve(
    query_frame: pd.DataFrame,
    catalog_frame: pd.DataFrame,
    query_vectors: np.ndarray,
    catalog_vectors: np.ndarray,
) -> pd.DataFrame:
    """Uma linha por consulta, com o que foi recuperado e o que era certo."""
    _refuse_shared_recordings(query_frame, catalog_frame)
    picks, dists = nearest(query_vectors, catalog_vectors)
    picks, dists = picks[:, 0], dists[:, 0]
    hit = catalog_frame.iloc[picks]
    out = pd.DataFrame(
        {
            "file_name": query_frame["file_name"].to_numpy(),
            "query_arm": query_frame["arm"].to_numpy(),
            "query_content": query_frame["content_id"].to_numpy(),
            "distance": dists,
            "retrieved_file": hit["file_name"].to_numpy(),
            "retrieved_arm": hit["arm"].to_numpy(),
        }
    )
    out["true_drive_level"] = query_frame["drive_level"].to_numpy()
    out["pred_drive_level"] = hit["drive_level"].to_numpy()
    out["true_drive_db"] = query_frame["drive_db_equivalente"].to_numpy()
    out["pred_drive_db"] = hit["drive_db_equivalente"].to_numpy()
    return out


def score(predictions: pd.DataFrame, alphabet: Mapping[str, int]) -> Dict[str, object]:
    """Acerto exato, acerto a um nivel e erro medio, com o acaso ao lado."""
    true = predictions["true_drive_level"].to_numpy()
    pred = predictions["pred_drive_level"].to_numpy()
    return {
        "n": int(len(predictions)),
        "drive_level": {
            "exact": float(np.mean(true == pred)),
            "chance": 1.0 / alphabet["drive_level"],
            "mae_levels": float(np.mean(np.abs(true - pred))),
            "within_one": float(np.mean(np.abs(true - pred) <= 1)),
        },
        "mae_db": float(
            np.mean(np.abs(predictions["true_drive_db"] - predictions["pred_drive_db"]))
        ),
    }


def alphabet(frame: pd.DataFrame) -> Dict[str, int]:
    """Quantos niveis ha neste recorte; o acaso sai daqui, nao da grade cheia."""
    return {"drive_level": int(frame["drive_level"].nunique())}


def drive_ladder(frame: pd.DataFrame) -> np.ndarray:
    """A escada de dB da referencia, um degrau por nivel de drive, em ordem."""
    return np.sort(frame.groupby("drive_level")["drive_db_equivalente"].first().to_numpy(float))


def _context(frame: pd.DataFrame) -> Dict[str, object]:
    """O que as figuras precisam saber do dataset sem reler o roster: a escada de
    dB da referencia e o estrato de cada arm."""
    return {
        "drive_db_ladder": [float(v) for v in drive_ladder(frame)],
        "strata": {str(arm): str(stratum) for arm, stratum
                   in frame.groupby("arm")["stratum"].first().items()},
    }


#: Que arms do catalogo cada consulta enxerga: os outros (a tarefa), so o dela
#: (a diagonal, o controle) ou todos (quando o catalogo ja vem recortado, como na
#: transferencia do leave-one-out).
CATALOG_ARMS = ("outros", "mesmo", "todos")


def retrieve_by_arm(
    queries: pd.DataFrame,
    catalog: pd.DataFrame,
    query_vectors: np.ndarray,
    catalog_vectors: np.ndarray,
    catalog_arms: str = "outros",
    by_prototype: bool = False,
) -> RetrievalResult:
    """A tarefa do POC II sobre uma representacao qualquer das duas particoes.

    E o protocolo unico que avalia o B0 e o codigo aprendido. `catalog_arms`
    (`CATALOG_ARMS`) diz que arms do catalogo entram na busca de cada consulta;
    com `by_prototype`, o catalogo e um item por (arm, nivel) (`prototypes`).
    """
    if catalog_arms not in CATALOG_ARMS:
        raise ValueError(f"catalog_arms desconhecido: {catalog_arms!r}. Ha {CATALOG_ARMS}")
    if len(queries) != len(query_vectors) or len(catalog) != len(catalog_vectors):
        raise ValueError(
            f"tabelas e vetores desalinhados: {len(queries)}/{len(query_vectors)} "
            f"consultas, {len(catalog)}/{len(catalog_vectors)} catalogo"
        )
    if by_prototype:
        # A media apaga a gravacao de cada item: a checagem vem antes dela.
        _refuse_shared_recordings(queries, catalog)
        catalog, catalog_vectors = prototypes(catalog, catalog_vectors)
    parts: List[pd.DataFrame] = []
    for arm in sorted(queries["arm"].unique()):
        q_where = np.flatnonzero((queries["arm"] == arm).to_numpy())
        keep = {"outros": catalog["arm"] != arm, "mesmo": catalog["arm"] == arm,
                "todos": catalog["arm"].notna()}[catalog_arms]
        c_where = np.flatnonzero(keep.to_numpy())
        parts.append(
            retrieve(
                queries.iloc[q_where].reset_index(drop=True),
                catalog.iloc[c_where].reset_index(drop=True),
                query_vectors[q_where],
                catalog_vectors[c_where],
            )
        )
    predictions = pd.concat(parts, ignore_index=True)

    sizes = alphabet(queries)
    metrics: Dict[str, object] = {
        "overall": score(predictions, sizes),
        "per_query_arm": {
            str(arm): score(part, sizes)
            for arm, part in predictions.groupby("query_arm", sort=True)
        },
        "catalog_arms": catalog_arms,
        "by_prototype": by_prototype,
        "alphabet": sizes,
        **_context(queries),
    }
    return RetrievalResult(predictions=predictions, metrics=metrics)


def retrieve_pairs(
    queries: pd.DataFrame,
    catalog: pd.DataFrame,
    query_vectors: np.ndarray,
    catalog_vectors: np.ndarray,
) -> pd.DataFrame:
    """A busca com o catalogo de um arm so por vez: uma linha por (arm da
    consulta, arm do catalogo, leitura), com `vizinho` (o render mais proximo) e
    `prototipo` (`prototypes`).

    E o caso de uso da proposta, em que o catalogo e o do equipamento que se
    tem, e nao os outros sete juntos, que deixam a consulta escolher o parceiro
    mais facil. A diagonal e o controle no proprio arm com o catalogo do mesmo
    tamanho dos outros pares.
    """
    rows: List[Dict[str, object]] = []
    for arm in sorted(catalog["arm"].unique()):
        keep = (catalog["arm"] == arm).to_numpy()
        for reading, by_prototype in (("vizinho", False), ("prototipo", True)):
            result = retrieve_by_arm(queries, catalog[keep].reset_index(drop=True),
                                     query_vectors, catalog_vectors[keep],
                                     catalog_arms="todos", by_prototype=by_prototype)
            for query_arm, numbers in result.metrics["per_query_arm"].items():
                rows.append({"query_arm": query_arm, "catalog_arm": str(arm),
                             "reading": reading,
                             "drive_exact": numbers["drive_level"]["exact"],
                             "mae_db": numbers["mae_db"]})
    return pd.DataFrame(rows)


def pair_summary(pairs: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Por leitura, a media dos pares de arms diferentes, a da diagonal e o pior par."""
    out: Dict[str, Dict[str, float]] = {}
    for reading, part in pairs.groupby("reading", sort=True):
        same = part["query_arm"] == part["catalog_arm"]
        out[str(reading)] = {
            "cross_drive_exact": float(part.loc[~same, "drive_exact"].mean()),
            "cross_mae_db": float(part.loc[~same, "mae_db"].mean()),
            "same_drive_exact": float(part.loc[same, "drive_exact"].mean()),
            "same_mae_db": float(part.loc[same, "mae_db"].mean()),
            "worst_drive_exact": float(part.loc[~same, "drive_exact"].min()),
        }
    return out


# --- baseline B0 --------------------------------------------------------------
def standardized_rows(store, standardizer, batch: int = 256) -> np.ndarray:
    """Cada linha do `store` padronizada e achatada: `(n, frequencia * tempo)`."""
    out = np.empty((len(store), int(np.prod(store.feature_shape))), dtype=np.float32)
    for block, features in store.stream(np.arange(len(store)), chunk=batch):
        out[block] = standardizer.transform(features).reshape(len(block), -1)
    return out


def baseline_b0(
    root: Path,
    arms: Optional[Sequence[str]] = None,
    split: str = "validacao",
) -> RetrievalResult:
    """B0: vizinho mais proximo na propria entrada do encoder, sem aprender nada.

    Mesma feature e mesma padronizacao por pixel (ajustada no treino) que o encoder
    recebe: a diferenca entre os dois e so o aprendizado.
    """
    from gefx.data.dataset import FeatureStore
    from gefx.training.scaling import PixelStandardizer

    query_key, catalog_key = EVAL_SPLITS[split]
    frames = split_frames(Path(root), arms)
    stores = {name: FeatureStore(Path(root), frames[name])
              for name in ("train", query_key, catalog_key)}
    standardizer = PixelStandardizer.fit(stores["train"])
    return retrieve_by_arm(
        frames[query_key], frames[catalog_key],
        standardized_rows(stores[query_key], standardizer),
        standardized_rows(stores[catalog_key], standardizer),
    )


# --- baseline B1 --------------------------------------------------------------
POC1_MODEL_DIR = Path("results/second_main_run/Spec/distortion")


def nearest_level(values: np.ndarray, ladder: np.ndarray) -> np.ndarray:
    """Nivel da escada mais proximo de cada valor continuo."""
    return np.abs(np.asarray(values)[:, None] - np.asarray(ladder)[None, :]).argmin(axis=1)


def readout(queries: pd.DataFrame, drive_db: np.ndarray, source: str,
            **extra: object) -> RetrievalResult:
    """Uma saida continua em dB lida sem catalogo: o degrau da escada mais proximo.

    E como o B1 e o controle escalar entram na mesma tabela da busca: o nivel e o
    dB respondidos sao os do degrau, como os de um item do catalogo, e a saida
    continua fica em `raw_drive_db`.
    """
    ladder = drive_ladder(queries)
    level = nearest_level(drive_db, ladder)
    out = pd.DataFrame(
        {
            "file_name": queries["file_name"].to_numpy(),
            "query_arm": queries["arm"].to_numpy(),
            "query_content": queries["content_id"].to_numpy(),
            "retrieved_arm": source,
            "retrieved_file": "",
            "distance": np.nan,
            "true_drive_level": queries["drive_level"].to_numpy(),
            "pred_drive_level": level,
            "true_drive_db": queries["drive_db_equivalente"].to_numpy(),
            "pred_drive_db": ladder[level],
            "raw_drive_db": drive_db,
        }
    )
    sizes = alphabet(queries)
    metrics: Dict[str, object] = {
        "overall": score(out, sizes),
        "per_query_arm": {
            str(arm): score(part, sizes)
            for arm, part in out.groupby("query_arm", sort=True)
        },
        **extra,
        "alphabet": sizes,
        **_context(queries),
    }
    return RetrievalResult(predictions=out, metrics=metrics)


def b1_drive_db(store, model_dir: Path = POC1_MODEL_DIR, batch: int = 256) -> np.ndarray:
    """A saida do regressor do POC I em `drive_db`, uma por linha do `store`.

    O `store` le o cache do `Spec`, a feature com que ele foi treinado, e o
    `TrainedChain` aplica os scalers dele, como no `crossimpl`.
    """
    from gefx.effects.catalog import EFFECT_PARAMETER_RANGES
    from gefx.training.inference import load_trained_chain

    spec = EFFECT_PARAMETER_RANGES["distortion"][0]
    lo, hi = float(spec["min"]), float(spec["max"])
    chain = load_trained_chain(model_dir)
    predicted = np.empty(len(store), dtype=float)
    for block, features in store.stream(np.arange(len(store)), chunk=batch):
        predicted[block] = chain.predict(features)[:, 0]
    return lo + predicted * (hi - lo)


def baseline_b1(
    root: Path,
    model_dir: Path = POC1_MODEL_DIR,
    split: str = "validacao",
    arms: Optional[Sequence[str]] = None,
) -> RetrievalResult:
    """B1: o regressor do POC I, sem retreino, aplicado aos arms do POC II.

    A saida ja esta em `drive_db`, a unidade de `drive_db_equivalente`, entao o erro
    sai em dB sem conversao. Em `pedalboard-tanh`, a mesma implementacao do
    treino, so muda a faixa de niveis.
    """
    from gefx.data.dataset import FeatureStore

    queries = split_frames(Path(root), arms)[EVAL_SPLITS[split][0]]
    drive_db = b1_drive_db(FeatureStore(Path(root), queries, "Spec"), model_dir)
    return readout(queries, drive_db, "(regressor POC I)",
                   model_dir=str(model_dir), feature="Spec")


# --- o codigo aprendido -------------------------------------------------------
def embed(model, store, standardizer, batch: int = 128) -> np.ndarray:
    """A saida de `model` para todas as linhas do `store`, na ordem do `frame`.

    E o `predict` do Keras sobre os lotes do `store`, lidos numa thread enquanto
    a GPU roda o anterior.
    """
    rows = np.arange(len(store))
    blocks = [rows[start:start + batch] for start in range(0, len(rows), batch)]
    return np.asarray(model.predict(store.batches(blocks, standardizer), verbose=0))


def search(model, frames: Mapping[str, pd.DataFrame], stores: Mapping[str, object],
           standardizer, split: str, batch: int = 128,
           catalog_arms: Sequence[str] = ("outros",)):
    """A busca de `split` com o codigo de `model`: um resultado por modo de
    `catalog_arms`, e os codigos das consultas."""
    query_key, catalog_key = EVAL_SPLITS[split]
    z_query = embed(model, stores[query_key], standardizer, batch)
    z_catalog = embed(model, stores[catalog_key], standardizer, batch)
    results = [retrieve_by_arm(frames[query_key], frames[catalog_key], z_query, z_catalog,
                               catalog_arms=mode) for mode in catalog_arms]
    return results, z_query


def drive_range(frame: pd.DataFrame) -> Tuple[float, float]:
    """Os extremos da escada em dB: o controle escalar preve dentro deles, em [0, 1]."""
    values = frame["drive_db_equivalente"]
    return float(values.min()), float(values.max())


def direct_readout(queries: pd.DataFrame, train_frame: pd.DataFrame,
                   predicted: np.ndarray) -> Dict[str, object]:
    """O controle escalar lido sem catalogo: o degrau da escada mais proximo, como no
    B1. O agregado, com `per_query_arm` ao lado (o `visto` do leave-one-out)."""
    lo, hi = drive_range(train_frame)
    metrics = readout(queries, lo + predicted * (hi - lo), "(leitura direta)").metrics
    return {**metrics["overall"], "per_query_arm": metrics["per_query_arm"]}


def evaluate(model, frames: Mapping[str, pd.DataFrame], stores: Mapping[str, object],
             standardizer, batch: int = 128,
             split: str = "validacao") -> Tuple[pd.DataFrame, Dict[str, object]]:
    """A tarefa do POC II sobre o codigo aprendido, pelo mesmo caminho do B0."""
    query_key, catalog_key = EVAL_SPLITS[split]
    arms = set(frames[catalog_key]["arm"].unique())
    if len(arms) < 2:
        raise ValueError(
            f"a tarefa entre implementacoes precisa de ao menos 2 arms no "
            f"catalogo, ha {sorted(arms)}. Use evaluate_at_end=False e meca "
            f"por fora."
        )
    queries, catalog = frames[query_key], frames[catalog_key]
    z_query = embed(model, stores[query_key], standardizer, batch)
    z_catalog = embed(model, stores[catalog_key], standardizer, batch)
    cross = retrieve_by_arm(queries, catalog, z_query, z_catalog)
    same = retrieve_by_arm(queries, catalog, z_query, z_catalog, catalog_arms="mesmo")
    prototype = retrieve_by_arm(queries, catalog, z_query, z_catalog, by_prototype=True)
    pairs = retrieve_pairs(queries, catalog, z_query, z_catalog)
    metrics: Dict[str, object] = dict(cross.metrics)
    metrics["split"] = split
    metrics["same_arm_control"] = same.metrics["overall"]
    metrics["prototype"] = {"overall": prototype.metrics["overall"],
                            "per_query_arm": prototype.metrics["per_query_arm"]}
    metrics["pairs"] = pairs.to_dict("records")
    metrics["pair_summary"] = pair_summary(pairs)
    if z_query.shape[1] == 1:
        metrics["direct_readout"] = direct_readout(frames[query_key], frames["train"],
                                                   z_query[:, 0])
    return cross.predictions, metrics
