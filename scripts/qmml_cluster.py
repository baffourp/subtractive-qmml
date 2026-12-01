#!/usr/bin/env python3
"""Command line for mechanical QM/ML (equivalent to qmml_ee.py --pc-scale 0)."""
import sys

from qmml.cluster import main

if __name__ == "__main__":
    sys.exit(main())
