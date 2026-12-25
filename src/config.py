"""Settings and Azure clients shared by train.py, predict.py and cleanup.py."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from azure.cognitiveservices.vision.customvision.training import CustomVisionTrainingClient
from azure.cognitiveservices.vision.customvision.prediction import CustomVisionPredictionClient
from msrest.authentication import ApiKeyCredentials

BASE_DIR = Path(__file__).resolve().parent.parent  # project root, above src/
IMAGES_DIR = BASE_DIR / "Images"
PUBLISH_NAME = "classifyModel"
PROJECT_ID = ""


def setup():
    """Configure logging and load the settings. Each script calls this first."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    load_dotenv()


def get_trainer():
    credentials = ApiKeyCredentials(
        in_headers={"Training-key": os.getenv("CUSTOM_VISION_TRAINING_KEY")}
    )
    return CustomVisionTrainingClient(os.getenv("CUSTOM_VISION_TRAINING_ENDPOINT"), credentials)


def get_predictor():
    credentials = ApiKeyCredentials(
        in_headers={"Prediction-key": os.getenv("CUSTOM_VISION_PREDICTION_KEY")}
    )
    return CustomVisionPredictionClient(os.getenv("CUSTOM_VISION_PREDICTION_ENDPOINT"), credentials)
