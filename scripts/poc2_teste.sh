#!/usr/bin/env bash
# A passada final do POC II: o teste, uma vez, com os modelos que o
# desenvolvimento deixou (scripts/poc2_validacao.sh). Nada aqui treina.
#
# Uso: bash scripts/poc2_teste.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

gefx disent retrieve --baseline b0 --split teste
gefx disent retrieve --baseline b1 --split teste
gefx disent evaluate --split teste
gefx disent probe --split teste
gefx disent between --run supcon --run supcon_s2 --run supcon_s3
# O leave-one-out e a curva reaproveitam as execucoes da validacao.
gefx disent loo --extra-seed 2 --split teste
# A condicao (2) da proposta: N-1 implementacoes sem o contrastivo.
gefx disent loo --technique regressao --extra-seed 2 --split teste
gefx disent diversity --held-out byod-mxr --split teste
gefx disent diversity --held-out byod-mxr --seed 2 --split teste \
  --results-dir results/disent/v2/validacao/encoder/diversidade_s2
# Os degraus da escada (scripts/poc2_escada.sh); o `poc2` e o encoder, acima.
for degrau in poc1 poc1_media poc2_fundo; do
  gefx disent evaluate --split teste --results-dir "results/disent/v2/validacao/escada/$degrau"
done
# Os degraus das duas cabecas (scripts/poc2_duas_cabecas.sh), com as sondas de z_e e z_c.
for degrau in trecho conteudo; do
  gefx disent evaluate --split teste --results-dir "results/disent/v2/validacao/duas_cabecas/$degrau"
  gefx disent probe --split teste --results-dir "results/disent/v2/validacao/duas_cabecas/$degrau"
  # So dentro do nivel: o catalogo todo do teste nao cabe na memoria (Grams de 25.600 x 25.600).
  gefx disent independence --split teste --within-only --results-dir "results/disent/v2/validacao/duas_cabecas/$degrau"
done
# A perda de HSIC (scripts/poc2_hsic.sh), λ = 10, e o controle com pedal embaralhado;
# a base de comparacao e duas_cabecas/conteudo, acima.
for variante in conteudo_l10 pedal_l10 pedal_embaralhado_l10; do
  gefx disent evaluate --split teste --results-dir "results/disent/v2/validacao/hsic/$variante"
  gefx disent probe --split teste --results-dir "results/disent/v2/validacao/hsic/$variante"
done
gefx disent plots --split teste
