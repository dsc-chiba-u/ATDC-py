"""Prints what the numerical results of this installation depend on: processor,
Python, the versions of the dependencies and the linear algebra library
behind NumPy. Run it when a result differs between two machines, and attach
its output to a bug report. The continuous integration prints it before the
tests.

With ``--check`` it also compares matrix products with sums that do not use
the linear algebra library and exits with status 1 if they differ (needs
only NumPy). Background: the BLAS bundled with NumPy 1.23 wheels (OpenBLAS
0.3.20) returned wrong products on a recent Intel server processor in the
continuous integration of this package (December 2026).

usage: python tools/environment.py [--check]
"""
import platform
import sys

SHAPES = [(60, 500, 3), (250, 400, 8), (500, 500, 12), (100, 2000, 30), (7, 5000, 50), (2, 300, 2), (300, 300, 9)]


def processor():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    print("processor :", processor())
    print("platform  :", platform.platform())
    print("python    :", sys.version.split()[0])
    for name in ("numpy", "scipy", "pandas", "sklearn", "matplotlib", "atdc"):
        try:
            module = __import__(name)
            print(f"{name:10s}:", module.__version__)
        except Exception as error:                                # report, do not stop
            print(f"{name:10s}: not importable ({error})")
    try:
        from threadpoolctl import threadpool_info
        for lib in threadpool_info():
            print("library   :", lib.get("internal_api"), lib.get("version"), "| kernels:", lib.get("architecture"),
                  "| threads:", lib.get("num_threads"))
    except Exception as error:
        print("library   : threadpoolctl not available:", error)


def check():
    """Largest difference between BLAS matrix products and plain sums, by shape; True if all agree."""
    import numpy as np

    good = True
    for m, n, d in SHAPES:
        rng = np.random.default_rng(m + n + d)
        Q, X = rng.standard_normal((m, d)), rng.standard_normal((n, d))
        error = float(np.abs(Q @ X.T - np.einsum("ik,jk->ij", Q, X, optimize=False)).max())
        good = good and error < 1e-10
        print(f"product   : {m} x {d} times {d} x {n}: largest error {error:.3g}", "" if error < 1e-10 else "WRONG")
    print("check     :", "matrix products are correct" if good else "MATRIX PRODUCTS ARE WRONG in this installation")
    return good


if __name__ == "__main__":
    main()
    if "--check" in sys.argv[1:] and not check():
        sys.exit(1)
