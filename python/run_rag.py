"""Run the RAG pipeline from the python/ directory by adding the project root to sys.path.

Usage: python run_rag.py
"""
import sys, os, runpy
HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Run the rag_pipeline as a module under package 'new'
try:
    runpy.run_module('new.rag_pipeline', run_name='__main__')
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
