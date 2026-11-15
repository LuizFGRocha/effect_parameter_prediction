#!/usr/bin/env bash
# Os termos de independencia (HSIC normalizado = CKA) sobre o encoder de duas
# cabecas (duas_cabecas/conteudo: --batch-by content --content-dim 32), na
# validacao. Sugestao da orientacao (2026-11-12); branch `hsic`.
#
#   hsic/conteudo_l<λ>   + λ CKA(z_e, z_c)
#   hsic/pedal_l<λ>      + λ CKA(z_e, pedal)
#
# Fase 1 (padrao): λ em {1, 10}, semente 1. Fase 2: FASE=2 LAMBDA_CONTEUDO=<λ>
# LAMBDA_PEDAL=<λ> roda as sementes 2 e 3 do λ escolhido. Cada variante ganha as
# sondas e a medida de independencia; a comparacao e por semente contra
# duas_cabecas/conteudo.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi

dados=${DADOS:-datasets/disent_v2}
raiz=${RAIZ:-results/disent/v2/validacao}
saida=$raiz/hsic
base=(--output-root "$dados" --technique supcon --batch-by content --content-dim 32)

if [ "${FASE:-1}" = controle ]; then
  # O rotulo de pedal embaralhado, no mesmo λ do termo de pedal: separa
  # independencia de efeito generico do termo sobre o z_e.
  for semente in 20260908 2 3; do
    echo "== pedal embaralhado λ=$LAMBDA_PEDAL semente $semente $(date)"
    gefx disent train "${base[@]}" --seed "$semente" --hsic-arm "$LAMBDA_PEDAL" \
      --hsic-shuffle-arm --results-dir "$saida/pedal_embaralhado_l$LAMBDA_PEDAL"
  done
  pasta=$saida/pedal_embaralhado_l$LAMBDA_PEDAL
  gefx disent probe --output-root "$dados" --results-dir "$pasta"
  gefx disent independence --output-root "$dados" --results-dir "$pasta"
  exit 0
fi
if [ "${FASE:-1}" = 1 ]; then
  rodadas=("conteudo 1 20260908" "conteudo 10 20260908" "pedal 1 20260908" "pedal 10 20260908")
else
  rodadas=()
  for semente in 2 3; do
    rodadas+=("conteudo $LAMBDA_CONTEUDO $semente" "pedal $LAMBDA_PEDAL $semente")
  done
fi

for rodada in "${rodadas[@]}"; do
  read -r termo lambda semente <<< "$rodada"
  flag=--hsic-content; [ "$termo" = pedal ] && flag=--hsic-arm
  pasta=$saida/${termo}_l$lambda
  echo "== $termo λ=$lambda semente $semente $(date)"
  gefx disent train "${base[@]}" --seed "$semente" "$flag" "$lambda" --results-dir "$pasta"
done

for pasta in "$saida"/*/; do
  echo "== sondas e independencia ${pasta} $(date)"
  gefx disent probe --output-root "$dados" --results-dir "$pasta"
  gefx disent independence --output-root "$dados" --results-dir "$pasta"
done
echo "== fim $(date)"
