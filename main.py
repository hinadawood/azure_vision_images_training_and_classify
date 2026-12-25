"""Train the model, classify the test images, then ask before cleaning up."""
from src import config
from src import cleanup
from src import predict
from src import train
import logging
import sys

logger = logging.getLogger(__name__)

def ask_yes_no(question):
    """Repeat the question until the user types yes or no. Return True for yes."""
    while True:
        answer = input(f"{question} (yes/no): ").strip().lower()
        if answer in ("yes", "no"):
            return answer == "yes"
        print("Please type yes or no.")


def main():
    config.setup()  # turns logging on before the first message
    step = "Training"
    try:
        if ask_yes_no(f"Start training a new project?"):
            logger.info("Starting training.")
            train.train_model()
            logger.info("Training completed. Predicting now...")
        else:
            logger.info("Skipping training.")
            config.PROJECT_ID = ""
            while not config.PROJECT_ID:
                config.PROJECT_ID = input("What is the Project Id ? Type it and press Enter: ").strip()

        step = "Prediction"
        predict.predict_test_images()

        step = "Cleanup"
        if ask_yes_no(f"Delete the trained project id ({config.PROJECT_ID}) ? This can't be undone."):
            logger.info("Deleting project.")
            cleanup.cleanup()
        else:
            logger.info("Project not deleted.")

    except Exception:
        logger.exception("%s failed.", step)  # includes the error and its traceback
        sys.exit(1)  # tells the terminal and other tools that the run failed
    finally:
        logger.info("Exiting program.")


if __name__ == "__main__":
    main()
