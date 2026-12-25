"""Delete the project created in the current session."""
import logging
from src import config

logger = logging.getLogger(__name__)

def cleanup():
    config.setup()
    trainer = config.get_trainer()
    projects = {project.id: project for project in trainer.get_projects()}
    for project in projects.values():
        print(f"{project.id}  {project.name}")


    project = projects.get(config.PROJECT_ID)
    if project is None:
        raise RuntimeError(f"No project with ID {config.PROJECT_ID}")

    # A published iteration has to be unpublished before the project can be deleted
    for iteration in trainer.get_iterations(project.id):
        if iteration.publish_name:
            trainer.unpublish_iteration(project.id, iteration.id)
    trainer.delete_project(project.id)
    logger.info("Deleted project: %s", project.name)
