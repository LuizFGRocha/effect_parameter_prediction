"""Independencia entre os codigos: o HSIC normalizado entre `z_e` e `z_c`, e de
cada um contra o rotulo de trecho, sobre execucoes ja treinadas.

Medida, nao perda: responde se as duas cabecas ja sao independentes sem um
termo que as force (o HSIC como perda foi sugerido na orientacao, 2026-11-12).

O HSIC (Gretton et al. 2005) e a covariancia cruzada entre dois codigos depois
de levados a um espaco de funcoes por um kernel; com kernel RBF e zero se e so
se os dois sao independentes. Normalizado, em [0, 1], e o CKA de Kornblith et
al. 2019. `gram_linear`, `gram_rbf`, `center_gram` e `cka` sao traducao linha a
linha do notebook oficial (google-research/google-research,
`representation_similarity/Demo.ipynb`, Apache-2.0), com os comentarios
originais em ingles; so o estimador nao enviesado (`unbiased`/`debiased`) ficou
de fora. Mantenha-os uma traducao.

O nulo de cada linha e o mesmo calculo com as linhas de um dos lados
embaralhadas: o valor que o estimador da sem dependencia nenhuma, com o mesmo n.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from gefx.data.grid import DATASET_ROOT

#: Os pares medidos e o que se espera de cada um. `content_id` (o trecho) e
#: `arm` (o pedal) entram por um kernel de igualdade.
PAIRS: Dict[tuple, str] = {
    ("z_e", "z_c"): "deve sair",
    ("z_e", "content_id"): "deve sair",
    ("z_e", "arm"): "deve sair",
    ("z_c", "content_id"): "deve ficar",
}

#: Dentro de cada nivel, como as sondas (`probes.WITHIN`): no catalogo todo o
#: nivel domina o `z_e` e esconde o conteudo, cuja direcao muda com o nivel.
WITHIN = "drive_level"

DEFAULT_PERMUTATIONS = 3


# --- traducao de representation_similarity/Demo.ipynb -------------------------
def gram_linear(x):
    """Compute Gram (kernel) matrix for a linear kernel.

    Args:
      x: A num_examples x num_features matrix of features.

    Returns:
      A num_examples x num_examples Gram matrix of examples.
    """
    return x.dot(x.T)


def gram_rbf(x, threshold=1.0):
    """Compute Gram (kernel) matrix for an RBF kernel.

    Args:
      x: A num_examples x num_features matrix of features.
      threshold: Fraction of median Euclidean distance to use as RBF kernel
        bandwidth. (This is the heuristic we use in the paper. There are other
        possible ways to set the bandwidth; we didn't try them.)

    Returns:
      A num_examples x num_examples Gram matrix of examples.
    """
    dot_products = x.dot(x.T)
    sq_norms = np.diag(dot_products)
    sq_distances = -2 * dot_products + sq_norms[:, None] + sq_norms[None, :]
    sq_median_distance = np.median(sq_distances)
    return np.exp(-sq_distances / (2 * threshold ** 2 * sq_median_distance))


def center_gram(gram):
    """Center a symmetric Gram matrix.

    This is equvialent to centering the (possibly infinite-dimensional) features
    induced by the kernel before computing the Gram matrix.

    Args:
      gram: A num_examples x num_examples symmetric matrix.

    Returns:
      A symmetric matrix with centered columns and rows.
    """
    if not np.allclose(gram, gram.T):
        raise ValueError('Input must be a symmetric matrix.')
    gram = gram.copy()

    means = np.mean(gram, 0, dtype=np.float64)
    means -= np.mean(means) / 2
    gram -= means[:, None]
    gram -= means[None, :]

    return gram


def cka(gram_x, gram_y):
    """Compute CKA.

    Args:
      gram_x: A num_examples x num_examples Gram matrix.
      gram_y: A num_examples x num_examples Gram matrix.

    Returns:
      The value of CKA between X and Y.
    """
    gram_x = center_gram(gram_x)
    gram_y = center_gram(gram_y)

    # Note: To obtain HSIC, this should be divided by (n-1)**2 (biased variant) or
    # n*(n-3) (unbiased variant), but this cancels for CKA.
    scaled_hsic = gram_x.ravel().dot(gram_y.ravel())

    normalization_x = np.linalg.norm(gram_x)
    normalization_y = np.linalg.norm(gram_y)
    return scaled_hsic / (normalization_x * normalization_y)


# --- o estudo -------------------------------------------------------------------
def gram_label(labels) -> np.ndarray:
    """O kernel de um rotulo: 1 entre linhas da mesma classe, 0 entre as outras."""
    labels = np.asarray(labels)
    return (labels[:, None] == labels[None, :]).astype(np.float64)


def _gram(values: np.ndarray, threshold: float) -> np.ndarray:
    if values.ndim == 1:
        return gram_label(values)
    return gram_rbf(np.asarray(values, dtype=np.float64), threshold)


def nhsic(x: np.ndarray, y: np.ndarray, permutations: int = DEFAULT_PERMUTATIONS,
          seed: int = 0, threshold: float = 1.0) -> Dict[str, float]:
    """O nHSIC entre `x` e `y` (codigos n x d, ou rotulos de tamanho n) e o nulo:
    a media com as linhas de `y` embaralhadas `permutations` vezes."""
    if len(x) != len(y):
        raise ValueError(f"{len(x)} e {len(y)} linhas")
    gram_x, gram_y = _gram(x, threshold), _gram(y, threshold)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        order = rng.permutation(len(y))
        null.append(cka(gram_x, gram_y[np.ix_(order, order)]))
    return {"nhsic": float(cka(gram_x, gram_y)),
            "nulo": float(np.mean(null)) if null else float("nan")}


def independence(codes: Dict[str, np.ndarray], frame: pd.DataFrame,
                 within: Optional[str] = WITHIN, permutations: int = DEFAULT_PERMUTATIONS,
                 seed: int = 0, threshold: float = 1.0) -> List[Dict[str, object]]:
    """Uma linha por par de `PAIRS` cujos dois lados existem (`codes` traz `z_e`
    e, se houver, `z_c`; os rotulos vem do `frame`). Com `within`, a media dos
    valores dentro de cada valor dessa coluna; sem, o catalogo todo."""
    for name, values in codes.items():
        if len(values) != len(frame):
            raise ValueError(f"{name}: {len(values)} codigos e {len(frame)} linhas")
    groups = (frame.groupby(within).indices.values() if within
              else [np.arange(len(frame))])
    rows = []
    for (left, right), meaning in PAIRS.items():
        sides = []
        for side in (left, right):
            if side in codes:
                sides.append(np.asarray(codes[side]))
            elif side in frame.columns:
                sides.append(frame[side].to_numpy())
            else:
                break
        if len(sides) < 2:
            continue
        parts = [nhsic(sides[0][rows_], sides[1][rows_], permutations, seed, threshold)
                 for rows_ in groups]
        rows.append({"x": left, "y": right, "meaning": meaning, "within": within or "",
                     "nhsic": float(np.mean([p["nhsic"] for p in parts])),
                     "nulo": float(np.mean([p["nulo"] for p in parts]))})
    return rows


def independence_study(
    results_dir: Path,
    dataset_root: Path = DATASET_ROOT,
    runs: Optional[Sequence[str]] = None,
    split: str = "validacao",
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
    within_only: bool = False,
) -> pd.DataFrame:
    """Os pares de `PAIRS`, dentro de cada nivel e no catalogo todo, para cada
    execucao em `results_dir` (ou so `runs`), sobre o catalogo de `split`.

    `within_only` deixa so a leitura dentro de cada nivel: no catalogo todo do
    teste (25.600 renders) os Grams sao 25.600 x 25.600, ~5 GB cada, e esgotaram
    a memoria da maquina (2026-11-20)."""
    from gefx.evaluation.probes import embed_run

    results_dir = Path(results_dir)
    if runs is None:
        from gefx.training.inference import list_runs

        runs = list_runs(results_dir)
    if not runs:
        raise FileNotFoundError(f"nenhuma execucao com run.json em {results_dir}")

    rows: List[Dict[str, object]] = []
    for name in runs:
        manifest, frame, z_e = embed_run(results_dir / name, dataset_root, split)
        codes = {"z_e": z_e}
        if manifest["config"].get("architecture", {}).get("content_dim"):
            codes["z_c"] = embed_run(results_dir / name, dataset_root, split, code="z_c")[2]
        frame = frame.reset_index(drop=True)
        for within in ((WITHIN,) if within_only else (WITHIN, None)):
            for row in independence(codes, frame, within, permutations, seed):
                rows.append({"run": name, "technique": manifest["config"]["technique"],
                             "split": split, "n": int(len(frame)), **row})
    return pd.DataFrame(rows)
