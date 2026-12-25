"""Create a project, upload the training images, train and publish the model."""
import logging
import os
import time
import uuid

from azure.cognitiveservices.vision.customvision.training.models import (
    ImageFileCreateBatch,
    ImageFileCreateEntry,
)

from src import config

logger = logging.getLogger(__name__)


def train_model():

    trainer = config.get_trainer()

    project_name = f"CustomVisionProject-{uuid.uuid4()}"
    # Multilabel scores each tag on its own, instead of comparing the tags with each other
    project = trainer.create_project(project_name, classification_type="Multilabel")
    logger.info("Created project: %s", project.name)

    # Create tags for the project
    rice_tag = trainer.create_tag(project.id, "Rice")
    bird_tag = trainer.create_tag(project.id, "Bird")

    # Upload images for each tag
    logger.info("Uploading training images from %s", config.IMAGES_DIR)
    image_list = []
    for folder, tag in (("Rice", rice_tag), ("Bird", bird_tag)):
        for image_num in range(1, 26):
            file_name = f"{folder.lower()}_{image_num}.jpg"
            contents = (config.IMAGES_DIR / folder / file_name).read_bytes()
            image_list.append(
                ImageFileCreateEntry(name=file_name, contents=contents, tag_ids=[tag.id])
            )

    upload_result = trainer.create_images_from_files(
        project.id, ImageFileCreateBatch(images=image_list)
    )

    if not upload_result.is_batch_successful:
        logger.error("Image upload failed.")
        for image in upload_result.images:
            if image.status != "OK":
                logger.error("Image %s failed with status: %s", image.source_url, image.status)
    else:
        logger.info("Successfully uploaded images.")

    # Train the project
    logger.info("Training the project...")
    iteration = trainer.train_project(project.id)
    while iteration.status == "Training":
        time.sleep(10)
        iteration = trainer.get_iteration(project.id, iteration.id)

    if iteration.status != "Completed":
        raise RuntimeError(f"Training ended with status: {iteration.status}")
    logger.info("Training completed.")

    # Publish the iteration
    trainer.publish_iteration(
        project.id,
        iteration.id,
        config.PUBLISH_NAME,
        os.getenv("CUSTOM_VISION_PREDICTION_RESOURCE_ID"),
    )
    logger.info("Published iteration: %s", config.PUBLISH_NAME)

    config.PROJECT_ID = project.id
    logger.info("PROJECT_ID: %s", project.id)
