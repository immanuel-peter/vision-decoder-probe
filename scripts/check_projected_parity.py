import argparse

import torch
from PIL import Image
from vtb.adapters.gemma4 import Gemma4Adapter
from vtb.adapters.muse_glimmer import MuseGlimmerAdapter
from vtb.adapters.nemotron35 import Nemotron35BoltAdapter, Nemotron35SuperAdapter
from vtb.adapters.nemotron_omni import NemotronOmniAdapter
from vtb.adapters.pe import Inkling2MiniAdapter
from vtb.adapters.qwen3_5 import Qwen4_35B_A3BAdapter, QwenAdapter

from vdp.adapters import get_adapter, list_adapters

VTB_MAP = {
    "qwen3_8": QwenAdapter,
    "qwen4_35b_a3b": Qwen4_35B_A3BAdapter,
    "inkling2_mini": Inkling2MiniAdapter,
    "muse_glimmer": MuseGlimmerAdapter,
    "gemma4_31b": Gemma4Adapter,
    "nemotron3_omni": NemotronOmniAdapter,
    "nemotron35_bolt": Nemotron35BoltAdapter,
    "nemotron35_super": Nemotron35SuperAdapter,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify vdp extract_projected parity against vtb.")
    ap.add_argument("--parent", required=True, choices=list_adapters())
    ap.add_argument("--atol", type=float, default=5e-2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    vdp_cls = get_adapter(args.parent)
    vtb_cls = VTB_MAP[args.parent]
    res = vdp_cls.spec.default_resolution

    torch.manual_seed(0)
    rgb = torch.randint(0, 256, (res, res, 3), dtype=torch.uint8).numpy()
    img = Image.fromarray(rgb)

    vtb_adapter = vtb_cls(resolution=res, device=args.device)
    prep = vtb_adapter.preprocess()
    vtb_inputs = vtb_adapter.collate([prep(img)])
    vtb_proj = None
    for fb in vtb_adapter.extract(vtb_inputs, ["img_0"]):
        if fb.stage == "projected":
            vtb_proj = fb.tokens.cpu()
    if vtb_proj is None:
        raise RuntimeError(f"vtb adapter {vtb_cls.__name__} did not emit a projected stage")
    del vtb_adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vdp_adapter = vdp_cls(resolution=res, device=args.device)
    vdp_adapter.load()
    batch = vdp_adapter.prepare_inputs([img], ["img_0"])
    vdp_proj = vdp_adapter.extract_projected(batch)

    if vdp_proj.shape != vtb_proj.shape:
        raise AssertionError(f"shape mismatch: vdp={tuple(vdp_proj.shape)} vs vtb={tuple(vtb_proj.shape)}")
    diff = (vdp_proj.float() - vtb_proj.float()).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    print(
        f"{'PASS' if max_diff <= args.atol else 'FAIL'} projected {args.parent} | "
        f"shape={tuple(vdp_proj.shape)} | max_diff={max_diff:.3e} | mean_diff={mean_diff:.3e}"
    )
    if max_diff > args.atol:
        raise AssertionError(f"projected parity failed: max_diff={max_diff:.6g} > atol={args.atol}")


if __name__ == "__main__":
    main()
