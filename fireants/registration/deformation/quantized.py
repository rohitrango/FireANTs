"""INT8 displacement ownership, with no persistent floating master field."""
import torch
from torch import nn
from torch.nn import functional as F
from fireants.interpolator.quantized import _ops, validate_amax


class _Decode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trigger, values, owner):
        ctx.owner = owner
        ctx.generation = owner._generation
        ctx.save_for_backward(values)
        return values.float() * (owner.amax / 127.0)

    @staticmethod
    def backward(ctx, gradient):
        ctx.saved_tensors  # Check that encode_ did not change values after forward.
        if ctx.owner._generation != ctx.generation:
            raise RuntimeError("displacement field was resized after forward")
        ctx.owner.accumulate_grad(gradient.float())
        return gradient.new_zeros(()), None, None


class QuantizedDisplacement(nn.Module):
    def __init__(self, shape, device, amax=0.25, rounding="stochastic", seed=0,
                 gradient_dtype=torch.float32):
        super().__init__()
        if len(shape) not in (4, 5) or shape[-1] != len(shape) - 2 or min(shape) <= 0:
            raise ValueError("expected displacement shape [B,H,W,2] or [B,D,H,W,3]")
        if rounding not in ("nearest", "stochastic"):
            raise ValueError("displacement_rounding must be 'nearest' or 'stochastic'")
        if gradient_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("displacement_grad_dtype must be torch.float32 or torch.bfloat16")
        amax = validate_amax(amax)
        self.register_buffer("values", torch.zeros(shape, dtype=torch.int8, device=device))
        self.register_buffer("_amax", torch.tensor(amax, dtype=torch.float64))
        self.register_buffer("_step", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("_seed", torch.tensor(int(seed), dtype=torch.int64))
        self.register_parameter("_grad_trigger", nn.Parameter(torch.zeros((), device=device)))
        self.rounding = rounding
        self.gradient_dtype = gradient_dtype
        self._generation = 0
        self.grad = None

    @property
    def amax(self):
        return float(self._amax)

    @property
    def shape(self):
        return self.values.shape

    @property
    def device(self):
        return self.values.device

    @property
    def dtype(self):
        return torch.int8

    @property
    def data(self):
        return self.decode(differentiable=False)

    def get_extra_state(self):
        return {"rounding": self.rounding, "gradient_dtype": str(self.gradient_dtype).split(".")[-1]}

    def set_extra_state(self, state):
        rounding = state["rounding"]
        if rounding not in ("nearest", "stochastic"):
            raise ValueError("invalid saved displacement rounding mode")
        self.rounding = rounding
        gradient_dtype = state.get("gradient_dtype", "float32")
        if gradient_dtype not in ("float32", "bfloat16"):
            raise ValueError("invalid saved displacement gradient dtype")
        self.gradient_dtype = getattr(torch, gradient_dtype)

    def decode(self, differentiable=True):
        if differentiable:
            return _Decode.apply(self._grad_trigger, self.values, self)
        return self.values.float() * (self.amax / 127.0)

    def accumulate_grad(self, gradient):
        if gradient.shape != self.shape or gradient.device != self.device:
            raise RuntimeError("displacement gradient must match the current field shape and device")
        gradient = gradient.detach().to(self.gradient_dtype)
        if self.grad is None:
            self.grad = gradient
        else:
            self.grad.add_(gradient)

    def zero_grad(self, set_to_none=True):
        self.grad = None
        self._grad_trigger.grad = None

    @torch.no_grad()
    def encode_(self, field):
        if tuple(field.shape) != tuple(self.shape) or field.device != self.device:
            raise ValueError("displacement update must match field shape and device")
        field = field.detach().contiguous()
        if field.dtype not in (torch.float32, torch.bfloat16):
            field = field.float()
        if field.is_cuda:
            encoded = _ops().quantize(field, self.amax, self.rounding == "stochastic",
                                      int(self._seed), int(self._step))
        else:
            scaled = (field.float() / (self.amax / 127.0)).clamp(-127, 127)
            if self.rounding == "nearest":
                encoded = scaled.round().to(torch.int8)
            else:
                generator = torch.Generator(device=field.device).manual_seed(int(self._seed) + int(self._step))
                lower = scaled.floor()
                encoded = (lower + (torch.rand(scaled.shape, device=field.device, generator=generator) < scaled-lower)).to(torch.int8)
        self.values.copy_(encoded)
        self._step.add_(1)
        return self

    @torch.no_grad()
    def resize_(self, size):
        if tuple(size) == tuple(self.shape[1:-1]):
            return self
        field = F.interpolate(self.data.movedim(-1, 1), size=size,
                              mode="bilinear" if len(size) == 2 else "trilinear",
                              align_corners=True).movedim(1, -1)
        self.values = torch.empty(field.shape, device=self.device, dtype=torch.int8)
        self._generation += 1
        self.encode_(field)
        self.zero_grad()
        return self
