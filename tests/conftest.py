import os
import sys

# Makes the local genopt package importable without installing it.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
