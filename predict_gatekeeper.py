import os
from argparse import ArgumentParser

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from algo.model import extract_latents, load_best_model
from config.latent_model import filename, rel_save
from datamodules.brain_module import BrainDataModule


def predict(path, model_name="GMM 1 Comp", output_csv="gatekeeper_predictions.csv"):
    experiment, _ = load_best_model(path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    experiment = experiment.to(device)

    datamodule = BrainDataModule(mode="eval", batch_size=8, step="eval")
    loader = datamodule.test_dataloader()
    outputs = extract_latents(experiment, loader)

    model_dir = os.path.join(path, rel_save, model_name)
    model = joblib.load(os.path.join(model_dir, filename))
    with open(os.path.join(model_dir, "gatekeeper_threshold.yaml")) as file:
        threshold = yaml.safe_load(file)["threshold"]

    scores = model.get_score(outputs["latent"])
    patient_ids = []
    for batch in loader:
        patient_ids.extend([str(patient_id) for patient_id in batch["patient_name"]])
        if len(patient_ids) >= len(scores):
            break
    patient_ids = patient_ids[: len(scores)]

    patch_df = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "score": scores,
            "threshold": threshold,
            "decision": np.where(scores <= threshold, "pass", "reject"),
        }
    )
    patient_df = patch_df.groupby("patient_id", as_index=False)["score"].max()
    patient_df["threshold"] = threshold
    patient_df["decision"] = np.where(patient_df["score"] <= threshold, "pass", "reject")
    patient_df.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}")
    return patient_df


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-p", "--path", required=True)
    parser.add_argument("--model_name", default="GMM 1 Comp")
    parser.add_argument("--output_csv", default="gatekeeper_predictions.csv")
    args = parser.parse_args()
    predict(args.path, model_name=args.model_name, output_csv=args.output_csv)
