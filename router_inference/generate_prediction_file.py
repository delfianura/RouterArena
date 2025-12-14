# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""
Generate Prediction File using ExampleRouter.

This script generates a prediction file using the ExampleRouter class,
which cycles through models in the config file. This is useful for
testing the RouterArena pipeline.

Usage:
    python router_inference/generate_prediction_file.py <router_name> <split>

    split: one of "sub_10", "full", or "robustness"
"""

import argparse
import json
import os
import sys
from typing import Dict, Any, List

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

from router_inference.router import ExampleRouter, BaseRouter
from router_inference.router.semantic_router_impl import SemanticRouterImpl

# Dataset file paths
DATASET_PATHS = {
    "sub_10": "./dataset/router_data_10.json",
    "full": "./dataset/router_data.json",
    "robustness": "./dataset/router_robustness.json",
}


def load_dataset(split: str) -> List[Dict[str, Any]]:
    """
    Load dataset file.

    Args:
        split: One of the supported dataset splits (sub_10, full, robustness)

    Returns:
        List of dataset entries
    """
    dataset_path = DATASET_PATHS.get(split)

    if not dataset_path:
        raise ValueError(
            f"Invalid split: {split}. Must be one of {list(DATASET_PATHS.keys())}"
        )

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def generate_predictions(
    dataset: List[Dict[str, Any]],
    router: BaseRouter,
    model_pool: List[str],
    split: str,
    include_optimality: bool = True,
    max_workers: int = 16,  # New parameter for thread pool size
) -> List[Dict[str, Any]]:
    """
    Generate predictions using the router, optionally including optimality entries.

    For the `full` split:
    - Generates 8400 regular entries
    - For sub_10 queries within the full split, generates optimality entries for other models

    For `robustness`:
    - Generates regular entries only (no optimality augmentation)

    Args:
        dataset: List of dataset entries
        router: Router instance to use for predictions
        model_pool: List of all models in the router's pool
        split: Dataset split ("sub_10", "full", or "robustness")
        include_optimality: Whether to include optimality entries (default: True for supported splits)
        max_workers: Number of worker threads for parallel processing (default: 16)

    Returns:
        List of prediction dictionaries including optimality entries when applicable
    """
    predictions = []

    # Only full/sub_10 support optimality augmentation
    if split not in {"sub_10", "full"}:
        include_optimality = False

    # Load sub_10 indices to identify which entries need optimality calculations
    sub10_indices = set()
    if include_optimality:
        try:
            sub10_dataset = load_dataset("sub_10")
            sub10_indices = {entry.get("global index") for entry in sub10_dataset}
            print(f"  Loaded {len(sub10_indices)} sub_10 indices for optimality calculation")
        except Exception as e:
            print(f"  Warning: Could not load sub_10 dataset: {e}")
            print("  Optimality entries will not be generated")
            include_optimality = False

    # Track selected models for sub_10 entries
    sub10_selected_models = {}  # {global_index: (selected_model, prompt)}

    # Process a single entry
    def process_entry(entry):
        global_index = entry.get("global index")
        prompt = entry.get("prompt_formatted") or entry.get("prompt")
        sub10_info = None

        if not global_index or not prompt:
            return None, None

        # Use the router to get prediction
        selected_model = router.get_prediction(prompt)

        # Track selected model for sub_10 entries
        if global_index in sub10_indices:
            sub10_info = (selected_model, prompt, global_index)

        # Create prediction entry
        prediction_entry = {
            "global index": global_index,
            "prompt": prompt,
            "prediction": selected_model,
            "generated_result": None,
            "cost": None,
            "accuracy": None,
            "for_optimality": False,
        }

        return prediction_entry, sub10_info

    # Process entries in parallel
    import concurrent.futures
    from tqdm import tqdm

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = [executor.submit(process_entry, entry) for entry in dataset]

        # Collect results with progress bar
        for future in tqdm(concurrent.futures.as_completed(futures),
                         total=len(dataset),
                         desc="Routing dataset",
                         unit="entry"):
            try:
                pred_entry, sub10_info = future.result()
                if pred_entry is not None:
                    predictions.append(pred_entry)
                if sub10_info is not None:
                    selected_model, prompt, global_index = sub10_info
                    sub10_selected_models[global_index] = (selected_model, prompt)
            except Exception as e:
                print(f"Error processing entry: {e}")

    # Generate optimality entries for sub_10 queries
    if include_optimality and sub10_selected_models:
        print(f"\n  Generating optimality entries for {len(sub10_selected_models)} sub_10 queries...")
        optimality_count = 0

        for global_index, (selected_model, prompt) in sub10_selected_models.items():
            other_models = [m for m in model_pool if m != selected_model]

            for model in other_models:
                optimality_entry = {
                    "global index": global_index,
                    "prompt": prompt,
                    "prediction": model,
                    "generated_result": None,
                    "cost": None,
                    "accuracy": None,
                    "for_optimality": True,
                }
                predictions.append(optimality_entry)
                optimality_count += 1

        print(f"  Generated {optimality_count} optimality entries")
        print(
            f"  Total entries: {len(predictions)} ({len(dataset)} regular + {optimality_count} optimality)"
        )

    return predictions

def save_predictions(
    predictions: List[Dict[str, Any]], router_name: str, split: str
) -> None:
    """
    Save predictions to file.

    Args:
        predictions: List of prediction dictionaries
        router_name: Name of the router
    """
    filename = router_name
    if split == "robustness":
        filename = f"{router_name}-robustness"
    prediction_path = f"./router_inference/predictions/{filename}.json"

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(prediction_path), exist_ok=True)

    with open(prediction_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print(f"✓ Saved {len(predictions)} predictions to {prediction_path}")


def main():
    """Main function to handle command line arguments and generate predictions."""
    parser = argparse.ArgumentParser(
        description="Generate prediction file using ExampleRouter"
    )
    parser.add_argument(
        "router_name",
        type=str,
        help="Name of the router (corresponds to config file)",
    )
    parser.add_argument(
        "split",
        type=str,
        choices=list(DATASET_PATHS.keys()),
        help="Dataset split: 'sub_10', 'full', or 'robustness'",
    )
    parser.add_argument(
        "--no-optimality",
        action="store_true",
        help="Skip generating optimality entries (default: include optimality entries)",
    )

    args = parser.parse_args()

    # Change to project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, "../"))
    os.chdir(base_dir)

    print(f"Generating predictions for router: {args.router_name}")
    print(f"Dataset split: {args.split}")
    print("=" * 80)

    # Initialize router
    print("\n[1] Initializing router...")

    ## You should replace ExampleRouter with your own router implementation.
    # Use SemanticRouterImpl for semantic-router, otherwise use ExampleRouter
    if args.router_name == "semantic-router":
        router = SemanticRouterImpl(args.router_name)
    else:
        router = ExampleRouter(args.router_name)

    print(f"✓ Router initialized: {router.router_name}")
    print(f"  Available models: {', '.join(router.models)}")

    # Load router config to get model pool
    print("\n[2] Loading router config...")
    config_path = f"./router_inference/config/{args.router_name}.json"

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    model_pool = config.get("pipeline_params", {}).get("models", [])
    print(f"✓ Model pool loaded: {len(model_pool)} models")
    print(f"  Models: {', '.join(model_pool)}")

    # Load dataset
    print("\n[3] Loading dataset...")
    dataset = load_dataset(args.split)
    print(f"✓ Dataset loaded: {len(dataset)} entries")

    # Generate predictions
    print("\n[4] Generating predictions...")
    include_optimality = not args.no_optimality
    optimality_reason = None
    if args.no_optimality:
        optimality_reason = "--no-optimality flag set"
    elif args.split not in {"sub_10", "full"}:
        optimality_reason = "not supported for robustness split"

    if optimality_reason:
        include_optimality = False
        print(f"  Skipping optimality entries ({optimality_reason})")
    else:
        print(
            "  Including optimality entries for automatic optimality score calculation"
        )

    predictions = generate_predictions(
        dataset, router, model_pool, args.split, include_optimality
    )
    print(f"✓ Generated {len(predictions)} total entries")

    # Save predictions
    print("\n[5] Saving predictions...")
    save_predictions(predictions, args.router_name, args.split)

    print("\n" + "=" * 80)
    print("✓ Prediction file generation completed!")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
