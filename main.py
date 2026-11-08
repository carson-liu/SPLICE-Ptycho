"""Generate data, train, or test the SPLICE reconstruction framework.

    python main.py --mode generate                                  # simulated AD_LTEM data -> data/
    python main.py --dataset ad_ltem --mode test                    # pretrained model
    python main.py --dataset experimental --mode test
    python main.py --dataset ad_ltem --mode train
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from datasets import ad_ltem, experimental, prepare_ad_ltem, prepare_experimental  # noqa: E402
from models import load_checkpoint  # noqa: E402
from simulation import generate_ad_ltem_dataset  # noqa: E402
from utils import (  # noqa: E402
    disable_tf32, evaluate, format_average_metrics, format_metrics, plot_patch_comparison, plot_stitched,
    reconstruct_patches, select_device, train_model,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "simulation" / "assets"
DATASETS = {
    "ad_ltem": dict(prepare=prepare_ad_ltem, stride=ad_ltem.CALIBRATION_STRIDE, patches=(0, 77, 140)),
    "experimental": dict(prepare=prepare_experimental, stride=experimental.CALIBRATION_STRIDE, patches=(0, 1830, 3599)),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="ad_ltem")
    parser.add_argument("--mode", choices=("test", "train", "generate"), default="test")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="test: checkpoint to evaluate; train: where to save the model")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--device", default=None)
    parser.add_argument("--radial-detectors", action="store_true",
                        help="train: radial virtual detectors only, without the implicit detector network")
    return parser.parse_args()


def print_results(dataset, result):
    for scope, title in (("patch", "Per-patch metrics"), ("stitched", "Stitched-field metrics")):
        print(f"{title}, {dataset} test region")
        for name in ("amplitude", "phase"):
            text = format_average_metrics(result[scope][name]) if scope == "patch" else format_metrics(result[scope][name])
            print(f"  {name.capitalize():10s} {text}")


def run_test(args, device):
    settings = DATASETS[args.dataset]
    path = args.checkpoint or ROOT / "checkpoints" / f"{args.dataset}.pth"
    out = args.output_dir or ROOT / "results" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    test_set = settings["prepare"](args.data_root).test_set
    model, ck = load_checkpoint(path, device)
    amp, phase = reconstruct_patches(model, test_set.diffraction, ck["amplitude_range"])
    result = evaluate(args.dataset, test_set, amp, phase, ck["amplitude_range"], ck["phase_range"])
    print(f"{path}: SPLICENet")
    images = result["images"]
    np.savez_compressed(out / "reconstruction.npz", amplitude=amp, phase=phase,
                        stitched_amplitude=images["amplitude_pred"], stitched_phase=images["phase_pred"])
    plt.close(plot_patch_comparison(test_set, amp, phase, settings["patches"], out / "patch_comparison.png"))
    plt.close(plot_stitched(images, result["stitched"], out / "stitched_reconstruction.png"))
    print_results(args.dataset, result)
    print(f"Patch and stitched reconstructions saved to {out}")


def run_train(args, device):
    settings = DATASETS[args.dataset]
    data = settings["prepare"](args.data_root)
    checkpoint = args.checkpoint or ROOT / "runs" / args.dataset / "model.pth"
    model = train_model(data, checkpoint, epochs=args.epochs, device=device,
                        dataset_name=args.dataset, calibration_stride=settings["stride"],
                        implicit=not args.radial_detectors)
    amp, phase = reconstruct_patches(model, data.test_set.diffraction, data.amplitude_range)
    print_results(args.dataset, evaluate(args.dataset, data.test_set, amp, phase, data.amplitude_range, data.phase_range))


def run_generate(args, device):
    if args.dataset != "ad_ltem":
        raise ValueError("Data generation is only available for AD_LTEM; see README.md for the experimental data.")
    generate_ad_ltem_dataset(ASSETS / "amplitude.tiff", ASSETS / "phase.tiff", ASSETS / "probe.npy", args.data_root,
                             paper_counts=ASSETS / "ad_ltem_counts.npz")


def main():
    args = parse_args()
    disable_tf32()
    if args.mode == "train":
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device) if args.device else select_device()
    {"test": run_test, "train": run_train, "generate": run_generate}[args.mode](args, device)


if __name__ == "__main__":
    main()
