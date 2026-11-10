#!/usr/bin/env bash
# A revisao de 2026-11-09, na validacao: reavalia o que ja esta treinado com o
# catalogo por prototipo e os pares de arms, e treina o leave-one-arm-out da
# regressao (a condicao 2 da proposta: N-1 implementacoes sem o contrastivo).
#
# Uso: bash scripts/poc2_revisao.sh    (~7 h de GPU, quase tudo o leave-one-out)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
V=results/disent/v2/validacao

echo "== reavaliacao $(date)"
for pasta in encoder escada/poc1 escada/poc1_media escada/poc2_fundo \
             duas_cabecas/trecho duas_cabecas/conteudo; do
  gefx disent evaluate --split validacao --results-dir "$V/$pasta"
done
# As execucoes ja existem: so a busca e refeita.
gefx disent loo --extra-seed 2
gefx disent diversity --held-out byod-mxr
gefx disent diversity --held-out byod-mxr --seed 2 --results-dir "$V/encoder/diversidade_s2"

echo "== leave-one-arm-out da regressao $(date)"
gefx disent loo --technique regressao --extra-seed 2
echo "== fim $(date)"
