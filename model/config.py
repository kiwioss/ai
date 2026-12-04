#Import--------------------------------------------------------------------------------
from dataclasses import dataclass


#Structure--------------------------------------------------------------------------------
@dataclass
class Config:
    vocab: int = 8192
    context: int = 768
    embed: int = 640
    numHeads: int = 10
    numLayers: int = 10
    dropOut: float = 0.1


#Training--------------------------------------------------------------------------------
@dataclass
class Train:
    batch: int = 16
    accumulate: int = 4
    rate: float = 3e-4
    interval: int = 100
    ceiling: int = 100_000 #max amount of training
    curve: int = 22_400 #learning curve


#Data--------------------------------------------------------------------------------
core = ["sc", "lg", "bi", "cm", "nu", "lw", "pr", "md", "en", "ec", "as", "ph", "mt"]
secShares = {"ch": 0.10, **{c: 0.065 for c in core}} #anything not listed shares the leftover 5.5 percent