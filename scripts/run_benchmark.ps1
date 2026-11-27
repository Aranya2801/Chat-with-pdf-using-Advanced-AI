# Windows version of run_benchmark.sh.  Usage:  .\scripts\run_benchmark.ps1 [-Neural]
param([switch]$Neural)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force data, results | Out-Null

if (-not (Test-Path data/dev-v2.0.json)) {
  Invoke-WebRequest https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json -OutFile data/dev-v2.0.json
}
if (-not (Test-Path data/glove100.gz)) {
  Invoke-WebRequest https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz -OutFile data/glove100.gz
}

function Run($cmd) { Write-Host ">> python $cmd"; python @($cmd -split ' '); if ($LASTEXITCODE) { exit $LASTEXITCODE } }

Run "-m eval.build_squad_pdf --out data/squad_pdf"
Run "-m eval.build_squad_pdf --out data/squad_pdf_2col --columns 2"
Run "-m eval.extraction"
Run "-m eval.retrieval --embedder glove:data/glove100.gz"
Run "-m eval.retrieval --root data/squad_pdf_2col --sizes 128 --strategies structured --settings library --tag _2col"
Run "-m eval.retrieval --root data/squad_pdf_2col --sizes 128 --strategies structured --settings library --no-columns --tag _2col_nocols"
Run "-m eval.abstention"
if ($Neural) {
  Run "-m eval.retrieval --embedder sbert:BAAI/bge-small-en-v1.5 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --sizes 128 --strategies structured --tag _bge"
}
Run "-m eval.analyze"
