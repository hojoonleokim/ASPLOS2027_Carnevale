"""Options of one compilation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CompileConfig:
    # fixed-point scales; with a gradient scale the graph is a training step, whose parameters are secret, too
    weight_scale: int = 1 << 16
    act_scale: int = 1 << 16
    grad_scale: int = 0

    # approximations of the nonlinear functions
    exp: str = "limited"  # "limited": 0 for x <= -600; "chain": one kernel without this limit
    softmax_iters: int = 8

    qkv_concat: bool = False  # one matrix product for the linear layers with the same input
    weight_pack: bool = False  # public weights as 16-bit or 32-bit integers
    pre_shared_inputs: tuple = ()  # inputs that are shares already
