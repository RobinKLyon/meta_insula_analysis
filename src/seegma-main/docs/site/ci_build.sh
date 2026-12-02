#!/usr/bin/env bash
# The website as the CI builds it, into docs/_site: the example report in the test environment
# (environments/seegma-linux-64.lock.yml), Quarto and quartodoc beside it, the API reference, the
# render and the link check. Linux, from the root of the repository, in the image
# condaforge/miniforge3 (conda and python on the PATH); QUARTO_VERSION picks Quarto.
set -euo pipefail
QUARTO_VERSION="${QUARTO_VERSION:-1.9.38}"

conda env create -q -p ./env -f environments/seegma-linux-64.lock.yml
./env/bin/python -m pip install -q -e . --no-deps
./env/bin/python tutorial/ex_stats.py > /dev/null

python -c "import sys, urllib.request as u; u.urlretrieve(sys.argv[1], 'quarto.tar.gz')" \
  "https://github.com/quarto-dev/quarto-cli/releases/download/v${QUARTO_VERSION}/quarto-${QUARTO_VERSION}-linux-amd64.tar.gz"
mkdir -p /opt/quarto
tar -xzf quarto.tar.gz -C /opt/quarto --strip-components=1
python -m pip install -q -r docs/site/requirements.txt

cd docs
python site/reference.py
/opt/quarto/bin/quarto render
python site/check_links.py
