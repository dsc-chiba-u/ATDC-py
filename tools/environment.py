"""Prints what the numerical results of this installation depend on: processor,
Python, the versions of the dependencies and the linear algebra library
behind NumPy. Run it when a result differs between two machines, and attach
its output to a bug report. The continuous integration prints it before the
tests.

usage: python tools/environment.py
"""
import platform
import sys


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


if __name__ == "__main__":
    main()
