from comfy.cli_args import args; args.cpu = True
import torch, comfy.samplers as S
from comfy.model_sampling import ModelSamplingFlux
from mode_explorer.runtime import scheduled_condition_identity as ident

class Cfg: sampling_settings = {"shift": 1.15}
ms = ModelSamplingFlux(Cfg())
x = torch.zeros(1, 4, 8, 8)

def native(intervals, t):
    act = [u for u, s, e in intervals if S.get_area_and_mult(
        {"model_conds": {}, "uuid": u, "timestep_start": s, "timestep_end": e}, x, t) is not None]
    return act[0] if len(act) == 1 else None

total = mism = 0
examples = []
for pct in [i / 100 for i in range(1, 100)] + [0.123456789, 0.876543219]:
    split = ms.percent_to_sigma(pct)
    intervals = (("early", ms.percent_to_sigma(0.0), split), ("late", split, ms.percent_to_sigma(1.0)))
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        base = torch.tensor(split, dtype=dtype)
        pts = [base]
        up = dn = base
        for _ in range(4):
            up = torch.nextafter(up, torch.tensor(2., dtype=dtype)) if dtype != torch.bfloat16 else (up.float() + 2**-8 * up.float()).to(dtype)
            dn = torch.nextafter(dn, torch.tensor(-1., dtype=dtype)) if dtype != torch.bfloat16 else (dn.float() - 2**-8 * dn.float()).to(dtype)
            pts += [up, dn]
        pts += [torch.tensor(v, dtype=dtype) for v in (1.0, 0.0, 0.5, 0.999, 0.001)]
        for t in pts:
            t1 = t.reshape(1)
            a, b = native(intervals, t1), ident(intervals, float(t1[0]), t1.dtype)
            total += 1
            if a != b:
                mism += 1
                examples.append((pct, str(dtype), float(t1[0]), a, b))
print("points", total, "mismatches", mism, examples[:5])
# scalar promotion check
for dt in (torch.float16, torch.bfloat16, torch.float32):
    v = 0.1
    print(dt, "tensor(v)==v:", bool(torch.tensor([v], dtype=dt)[0] == v), " >v:", bool(torch.tensor([v], dtype=dt)[0] > v))
