"""Grouped photon-number probability evaluation.

Query plans and evaluation are implemented in the pnr_engine package.
"""
from phoracle._physics.pnr_engine.plan import compile_query_plan
from phoracle._physics.pnr_engine.kernel import evaluate_query_plan, prepare_query_plan

__all__ = ["compile_query_plan", "prepare_query_plan", "evaluate_query_plan"]
