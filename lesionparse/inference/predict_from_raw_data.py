import argparse
import json
import re
from pathlib import Path

import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from lesionparse.inference.predictor import LesionParsePredictor, model_folder
from lesionparse.inference.prompts import build_request, load_vocabulary

CITATION = ("Rokuss, M., Valanarasu, J. M. J., Usuyama, N., et al.\n"
            "LesionParse: Learning 3D Lesion Segmentation from Masks and Routine\n"
            "Radiology Reports through Visual Understanding (2026).")


def print_table(records: list[dict], columns: tuple[str, ...]) -> None:
    """One row per prompt, followed by the notes on prompts outside the training names."""
    console, table = Console(markup=False, highlight=False), Table()
    for column in columns:
        table.add_column(column.capitalize(), overflow="fold")
    for record in records:
        table.add_row(*(str(record[column]) for column in columns))
    console.print(table)
    for record in records:
        if record["note"]:
            console.print(f"Note: {record['note']}", style="yellow")


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment lesions in a CT scan from text prompts.")
    parser.add_argument("-i", "--input", help="CT scan (.nii or .nii.gz)")
    parser.add_argument("-o", "--output", help="output folder")
    parser.add_argument("-m", "--model", help="folder with the weights (default: download the released weights)")
    parser.add_argument("-p", "--prompts", required=True, nargs="+", help='findings or organs, e.g. "liver lesion" "kidney"')
    parser.add_argument("--free-text", action="store_true", help="send the prompts to the model as typed")
    parser.add_argument("--show-requests", action="store_true",
                        help="print the request for every prompt and exit, without running the model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--low-memory", action="store_true", help="for GPUs with 12 GB: one window at a time")
    args = parser.parse_args()

    if args.show_requests:
        vocabulary = load_vocabulary(model_folder(args.model, "prompts.json"))
        records = []
        for prompt in args.prompts:
            request, note = (prompt, None) if args.free_text else build_request(prompt, vocabulary)
            records.append({"prompt": prompt, "request": request, "note": note})
        print_table(records, ("prompt", "request"))
        return
    if not (args.input and args.output):
        parser.error("-i and -o are required")
    if not Path(args.input).is_file():
        raise FileNotFoundError(f"No such file: '{args.input}'")

    Console(highlight=False).print(Panel(CITATION, title="Please cite when using LesionParse", expand=False))
    predictor = LesionParsePredictor(args.model, torch.device(args.device), 1 if args.low_memory else 2)
    reader = NibabelIOWithReorient()
    image, properties = reader.read_images([args.input])
    masks, records = predictor.predict_single_image(image, args.prompts, args.free_text)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    case = Path(args.input).name.removesuffix(".gz").removesuffix(".nii")
    for mask, record in zip(masks, records):
        record["mask"] = f"{case}_{re.sub(r'[^A-Za-z0-9]+', '_', record['prompt']).strip('_')[:60]}.nii.gz"
        record["voxels"] = int(mask.sum())
        reader.write_seg(mask, str(output / record["mask"]), properties)
    print_table(records, ("prompt", "request", "voxels", "mask"))
    (output / f"{case}_answers.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
