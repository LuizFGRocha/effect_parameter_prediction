#!/usr/bin/env bash
# O desenvolvimento do POC II: so a validacao. Encoder `poc2` (a CNN do POC I +
# media no tempo + filtros (32, 64)), ate 20.000 passos com a taxa em
# cosseno (como o SupCon oficial), rodado inteiro; ficam os pesos do minimo do erro
# de validacao.
# Grava em results/disent/v2/validacao/. O teste fica para scripts/poc2_teste.sh.
#
# Uso: bash scripts/poc2_validacao.sh    (~17 h de GPU: ~3 h a escada de tecnicas,
# ~8 h o leave-one-arm-out, ~6 h a curva de diversidade (duas sementes cada))
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "== baselines $(date)"
gefx disent retrieve --baseline b0
gefx disent retrieve --baseline b1

for semente in 20260908 2 3; do
  echo "== encoder e controles, semente $semente $(date)"
  gefx disent train --seed "$semente" \
    --technique random_encoder --technique bn_only --technique supcon --technique regressao
done

echo "== leave-one-arm-out $(date)"
# Duas sementes: o custo por arm tem so 800 consultas.
gefx disent loo --extra-seed 2
# A condicao (2) da proposta: N-1 implementacoes sem o contrastivo (~7 h).
gefx disent loo --technique regressao --extra-seed 2
echo "== curva de diversidade $(date)"
# O ultimo ponto (todos os arms menos o byod-mxr) e a execucao do leave-one-out
# da mesma semente.
gefx disent diversity --held-out byod-mxr
gefx disent diversity --held-out byod-mxr --seed 2 \
  --results-dir results/disent/v2/validacao/encoder/diversidade_s2

echo "== sondas $(date)"
gefx disent probe
echo "== figuras $(date)"
gefx disent plots
echo "== fim $(date)"
