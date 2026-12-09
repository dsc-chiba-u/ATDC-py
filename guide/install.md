# Installation

<!-- python -->
## Requirements

Python 3.10 or later on Linux, macOS or Windows. The package is pure Python;
no compiler is needed. Dependencies (installed automatically): numpy ≥ 1.24,
scipy ≥ 1.9, pandas ≥ 1.5, scikit-learn ≥ 1.3, matplotlib ≥ 3.6. The R
package is not needed.

## Install

Until the first release is on PyPI, install from GitHub:

```sh
pip install git+https://github.com/dsc-chiba-u/ATDC-py
```

After the release:

```sh
pip install atdc
```

For development (tests, linter, documentation tools):

```sh
git clone https://github.com/dsc-chiba-u/ATDC-py
cd ATDC-py
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests
```
<!-- /python -->
<!-- r -->
## Requirements

R 4.1 or later on Linux, macOS or Windows. The package has no compiled code.
Imported packages (installed automatically): RANN, jsonlite, withr. Python
is not needed.

## Install

Until the first release is on CRAN, install from GitHub:

```sh
Rscript -e 'install.packages("remotes"); remotes::install_github("dsc-chiba-u/ATDC-r")'
```

After the release:

```sh
Rscript -e 'install.packages("atdc")'
```

For development, clone the repository and use the usual tools
(`R CMD build`, `R CMD check`, or `devtools::check()`); the vignettes need
knitr and rmarkdown.
<!-- /r -->

## Check the installation

```python
import atdc
from atdc import ATDC, load_example

print(atdc.__version__, "specification", atdc.SPEC_VERSION)
model = ATDC(random_state=0).fit(load_example())
print(model.n_clusters_)
```
```r
library(atdc)

cat(as.character(packageVersion("atdc")), "specification", spec_version(), "\n")
fit <- atdc(load_example(), seed = 0)
fit$n_clusters
```
<!-- output -->

The example data have five groups; both packages report five clusters.

## Using R and Python together

The two packages are independent: install either, or both. They implement
the same specification, and a fit made in one language can be repeated in
the other by passing its vertex rows; see
[R and Python side by side](r-python.md).

<!-- python -->
## If results differ between machines

`python tools/environment.py --check` (in the repository of the package)
prints the processor, the versions and the linear algebra library behind
NumPy, and compares matrix products with plain sums. NumPy 1.23 is not
supported for this reason: its wheels bundle a library (OpenBLAS 0.3.20)
that returned wrong matrix products on a recent Intel server processor.
<!-- /python -->

## Threads

ATDC itself is single-threaded. The linear algebra library behind NumPy or R
(BLAS) may use several threads for the matrix products of the neighbour
search in many columns; the usual environment variables
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) control that.
