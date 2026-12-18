import argparse
from dataclasses import dataclass

import torch
from PIL import Image
from vtb.adapters.common import default_device

from vdp.adapters import ParentAdapter, get_adapter, list_adapters
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.types import DepthSchedule


@dataclass(frozen=True)
class ParityReport:
    max_hidden_abs_diff: float
    max_causal_abs_diff: float
    grid_hw: tuple[int, int]
    checked_layers: list[int]


def _apply_final_norm(adapter: ParentAdapter, hidden: torch.Tensor) -> torch.Tensor:
    norm = adapter.final_norm()
    param = next(norm.parameters(), None)
    device = param.device if param is not None else hidden.device
    with torch.inference_mode():
        return norm(hidden.to(device)).cpu()


def check_hidden_state_parity(
    adapter: ParentAdapter,
    images: list[Image.Image],
    layer_indices: list[int],
    *,
    atol: float = 1e-2,
) -> float:
    """Verify ResidualTap captured states match stock output_hidden_states."""
    image_ids = [f"parity_{i}" for i in range(len(images))]
    batch = adapter.prepare_inputs(images, image_ids)
    block_indices = [layer - 1 for layer in layer_indices]

    stock = adapter.forward_prefill(batch, output_hidden_states=True)
    hidden_states = stock.hidden_states

    with ResidualTap(
        adapter.decoder_layers(),
        block_indices,
        transform=lambda h: batch.extract_image_tokens(h, image_index=0),
        early_stop=True,
        to_cpu=True,
    ) as captured:
        run_with_early_stop(adapter.forward_prefill, batch)

    num_layers = len(adapter.decoder_layers())
    apply_final_norm = getattr(adapter, "hidden_states_includes_final_norm", True)
    max_diff = 0.0
    for layer_idx in layer_indices:
        expected = batch.extract_image_tokens(hidden_states[layer_idx], image_index=0).cpu()
        actual = captured[layer_idx - 1]
        if apply_final_norm and layer_idx == num_layers:
            actual = _apply_final_norm(adapter, actual)
        diff = float((actual.float() - expected.float()).abs().max().item())
        max_diff = max(max_diff, diff)
        if diff > atol:
            raise AssertionError(
                f"parity failed at layer {layer_idx}: max_abs_diff={diff:.6g} > atol={atol}"
            )
    return max_diff


def check_causal_invariance(
    adapter: ParentAdapter,
    images: list[Image.Image],
    layer_indices: list[int],
    *,
    suffix_a: str = "One two three four five six seven eight",
    suffix_b: str = "Red blue green yellow orange purple pink black",
    atol: float = 0.0,
) -> float:
    """Verify image-token hidden states are invariant to text appended after the image."""
    image_ids = [f"causal_{i}" for i in range(len(images))]
    batch_a = adapter.prepare_inputs(images, image_ids, text_suffix=suffix_a)
    batch_b = adapter.prepare_inputs(images, image_ids, text_suffix=suffix_b)
    block_indices = [layer - 1 for layer in layer_indices]

    with ResidualTap(
        adapter.decoder_layers(),
        block_indices,
        transform=lambda h: batch_a.extract_image_tokens(h, image_index=0),
        early_stop=True,
        to_cpu=True,
    ) as cap_a:
        run_with_early_stop(adapter.forward_prefill, batch_a)

    with ResidualTap(
        adapter.decoder_layers(),
        block_indices,
        transform=lambda h: batch_b.extract_image_tokens(h, image_index=0),
        early_stop=True,
        to_cpu=True,
    ) as cap_b:
        run_with_early_stop(adapter.forward_prefill, batch_b)

    max_diff = 0.0
    for layer_idx in layer_indices:
        diff = float((cap_a[layer_idx - 1].float() - cap_b[layer_idx - 1].float()).abs().max().item())
        max_diff = max(max_diff, diff)
        if diff > atol:
            raise AssertionError(
                f"causal invariance failed at layer {layer_idx}: max_abs_diff={diff:.6g} > atol={atol}"
            )
    return max_diff


def run_parity_suite(
    adapter: ParentAdapter,
    images: list[Image.Image],
    *,
    depths: int = 4,
    atol: float = 1e-2,
    causal_atol: float = 0.0,
) -> ParityReport:
    schedule = DepthSchedule(len(adapter.decoder_layers()), depths)
    layer_indices = schedule.layer_indices()
    batch = adapter.prepare_inputs(images, [f"img_{i}" for i in range(len(images))])
    grid_hw = batch.spans[0][0].grid_hw
    hidden_diff = check_hidden_state_parity(adapter, images, layer_indices, atol=atol)
    causal_diff = check_causal_invariance(adapter, images, layer_indices, atol=causal_atol)
    return ParityReport(
        max_hidden_abs_diff=hidden_diff,
        max_causal_abs_diff=causal_diff,
        grid_hw=grid_hw,
        checked_layers=layer_indices,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-0 parity & causal-mask gatekeeper checks.")
    parser.add_argument("--parent", required=True, choices=list_adapters())
    parser.add_argument("--depths", type=int, default=8)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--causal-atol", type=float, default=1e-5)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    adapter_cls = get_adapter(args.parent)
    adapter = adapter_cls(device=args.device or default_device())
    adapter.load()

    torch.manual_seed(0)
    rgb = torch.randint(0, 256, (adapter.resolution, adapter.resolution, 3), dtype=torch.uint8).numpy()
    report = run_parity_suite(
        adapter,
        [Image.fromarray(rgb)],
        depths=args.depths,
        atol=args.atol,
        causal_atol=args.causal_atol,
    )
    print(
        f"PASS {args.parent} | grid={report.grid_hw} | layers={report.checked_layers} | "
        f"hidden_diff={report.max_hidden_abs_diff:.3e} | causal_diff={report.max_causal_abs_diff:.3e}"
    )


if __name__ == "__main__":
    main()
