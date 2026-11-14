"""O HSIC normalizado (CKA) como perda: a independencia entre `z_e` e `z_c`, ou
entre `z_e` e o pedal, que a orientacao sugeriu (2026-11-12).

E a mesma conta de `evaluation/independence.py` -- traducao do notebook oficial
de Kornblith et al. 2019 (google-research, `representation_similarity`,
Apache-2.0) -- em TensorFlow, para que a perda e a medida usem a mesma regua:
o RBF com a banda na mediana das distancias ao quadrado (a mediana de numpy,
media dos dois do meio), o Gram centrado e o CKA. Duas diferencas, as duas
porque aqui ha gradiente: a banda passa por `stop_gradient` (o notebook so
mede; sem isso a rede poderia baixar a perda mexendo na propria regua) e a
checagem de simetria saiu (o Gram e simetrico por construcao).
`tests/training/test_hsic.py` confere a conta contra a versao numpy.
"""
from __future__ import annotations


def gram_rbf(x, threshold=1.0):
    import tensorflow as tf

    dot_products = tf.matmul(x, x, transpose_b=True)
    sq_norms = tf.linalg.diag_part(dot_products)
    sq_distances = -2 * dot_products + sq_norms[:, None] + sq_norms[None, :]
    flat = tf.sort(tf.reshape(sq_distances, [-1]))
    size = tf.shape(flat)[0]
    sq_median_distance = tf.stop_gradient(
        (flat[(size - 1) // 2] + flat[size // 2]) / 2)
    return tf.exp(-sq_distances / (2 * threshold ** 2 * sq_median_distance))


def gram_label(labels):
    """1 entre linhas do mesmo rotulo, 0 entre as outras (como em `independence`)."""
    import tensorflow as tf

    labels = tf.reshape(labels, [-1])
    return tf.cast(tf.equal(labels[:, None], labels[None, :]), tf.float32)


def center_gram(gram):
    import tensorflow as tf

    means = tf.reduce_mean(gram, 0)
    means -= tf.reduce_mean(means) / 2
    return gram - means[:, None] - means[None, :]


def cka(gram_x, gram_y):
    import tensorflow as tf

    gram_x = center_gram(gram_x)
    gram_y = center_gram(gram_y)
    scaled_hsic = tf.reduce_sum(gram_x * gram_y)
    return scaled_hsic / (tf.norm(gram_x) * tf.norm(gram_y))


def independence_loss(effect_dim: int, content_weight: float = 0.0, arm_weight: float = 0.0):
    """A perda do Keras sobre a saida `[z_e | z_c]` (ou so `z_e`), rotulada pelo
    pedal de cada linha: `content_weight * CKA(z_e, z_c) + arm_weight *
    CKA(z_e, pedal)`."""

    def loss(arm, codes):
        import tensorflow as tf

        z_e = codes[:, :effect_dim]
        gram_e = gram_rbf(z_e)
        total = tf.constant(0.0)
        if content_weight:
            total += content_weight * cka(gram_e, gram_rbf(codes[:, effect_dim:]))
        if arm_weight:
            total += arm_weight * cka(gram_e, gram_label(arm))
        return total

    return loss
