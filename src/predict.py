"""Classify the images in Images/Test with the model that train.py published."""
import logging
import time
from src import config

logger = logging.getLogger(__name__)

THRESHOLD = 0.8  # minimum score for a tag to count as a yes

def predict_test_images():
    config.setup()
    if not config.PROJECT_ID:
        raise RuntimeError("No trained model found.")
    predictor = config.get_predictor()

    for image_path in sorted((config.IMAGES_DIR / "Test").iterdir()):
        if image_path.name == ".DS_Store":  # macOS Finder metadata, not an image
            continue
        logger.info("Predictions for image: %s", image_path.name)
        prediction = predictor.classify_image(
            config.PROJECT_ID, config.PUBLISH_NAME, image_path.read_bytes()
        )
        time.sleep(1)  # free tier allows 2 predictions per second

        for result in prediction.predictions:
            logger.info("Tag: %s, Probability: %.2f", result.tag_name, result.probability)

        matches = [p.tag_name for p in prediction.predictions if p.probability >= THRESHOLD]
        logger.info("Result for %s: %s", image_path.name, ", ".join(matches) or "none")
        logger.info("--------------------------------------------------")
