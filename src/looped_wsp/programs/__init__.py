"""Compiled weight-space programs."""

from looped_wsp.programs.maze_bfs import MazeBFSProgram
from looped_wsp.programs.parity_chain import ParityChainProgram
from looped_wsp.programs.taint_reachability import TaintReachabilityProgram

PROGRAMS = {
    "maze": MazeBFSProgram,
    "taint": TaintReachabilityProgram,
    "parity": ParityChainProgram,
}

__all__ = [
    "MazeBFSProgram",
    "ParityChainProgram",
    "PROGRAMS",
    "TaintReachabilityProgram",
]
