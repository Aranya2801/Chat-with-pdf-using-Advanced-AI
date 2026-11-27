#!/usr/bin/env bash
# Rebuilds every number in results/. ~10 min on a laptop CPU for the default (BM25 + GloVe) runs.
# Pass NEURAL=1 to also run bge-small + cross-encoder (needs sentence-transformers, ~30-60 min on CPU).
set -euo pipefail
mkdir -p data results

[ -f data/dev-v2.0.json ] || curl -L -o data/dev-v2.0.json \
  https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json
[ -f data/glove100.gz ] || curl -L -o data/glove100.gz \
  https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz

python -m eval.build_squad_pdf --out data/squad_pdf
python -m eval.build_squad_pdf --out data/squad_pdf_2col --columns 2

python -m eval.extraction
python -m eval.retrieval --embedder glove:data/glove100.gz
python -m eval.retrieval --root data/squad_pdf_2col --sizes 128 --strategies structured --settings library --tag _2col
python -m eval.retrieval --root data/squad_pdf_2col --sizes 128 --strategies structured --settings library --no-columns --tag _2col_nocols
python -m eval.abstention

if [ "${NEURAL:-0}" = "1" ]; then
  python -m eval.retrieval --embedder sbert:BAAI/bge-small-en-v1.5 \
    --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --sizes 128 --strategies structured --tag _bge
fi

python -m eval.analyze
