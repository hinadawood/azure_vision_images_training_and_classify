"""Unit tests for main.py and the scripts in src/.

The Azure clients are fakes, so there are no network calls and no real
credentials. load_dotenv is stubbed so the real environment file is never read,
and PROJECT_ID is reset for each test.
"""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from azure.cognitiveservices.vision.customvision import prediction, training

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from src import cleanup, config, predict, train  # noqa: E402

IMAGES = ROOT / "Images"
TEST_IMAGES = sorted((IMAGES / "Test").glob("*.jpg"))

FAKE_ENV = {
    "CUSTOM_VISION_TRAINING_KEY": "fake-training-key",
    "CUSTOM_VISION_PREDICTION_KEY": "fake-prediction-key",
    "CUSTOM_VISION_TRAINING_ENDPOINT": "https://training.example.test/",
    "CUSTOM_VISION_PREDICTION_ENDPOINT": "https://prediction.example.test/",
    "CUSTOM_VISION_PREDICTION_RESOURCE_ID": "fake-resource-id",
}


def iteration(status, iteration_id="iter-1", publish_name=None):
    return SimpleNamespace(id=iteration_id, status=status, publish_name=publish_name)


@pytest.fixture
def azure(monkeypatch):
    """Fake trainer and predictor, autospecced so wrong call signatures fail."""
    trainer = create_autospec(training.CustomVisionTrainingClient, instance=True)
    predictor = create_autospec(prediction.CustomVisionPredictionClient, instance=True)
    created = {}

    def make_trainer(endpoint, credentials):
        created["trainer"] = (endpoint, credentials)
        return trainer

    def make_predictor(endpoint, credentials):
        created["predictor"] = (endpoint, credentials)
        return predictor

    monkeypatch.setattr(config, "CustomVisionTrainingClient", make_trainer)
    monkeypatch.setattr(config, "CustomVisionPredictionClient", make_predictor)
    monkeypatch.setattr(config, "load_dotenv", lambda *ignored_args, **ignored_kwargs: False)
    monkeypatch.setattr(config, "PROJECT_ID", "")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)

    trainer.get_projects.return_value = []
    trainer.create_project.side_effect = lambda project_name, **ignored_kwargs: SimpleNamespace(
        id="proj-1", name=project_name
    )
    trainer.create_tag.side_effect = lambda project_id, tag_name: SimpleNamespace(id=f"tag-{tag_name}")
    trainer.create_images_from_files.return_value = SimpleNamespace(
        is_batch_successful=True, images=[]
    )
    trainer.train_project.return_value = iteration("Training")
    trainer.get_iteration.return_value = iteration("Completed")
    predictor.classify_image.return_value = SimpleNamespace(
        predictions=[SimpleNamespace(tag_name="Rice", probability=0.9876)]
    )
    return SimpleNamespace(
        trainer=trainer, predictor=predictor, created=created
    )


def save_model(azure, project_id="proj-1"):
    config.PROJECT_ID = project_id


def uploaded_images(azure):
    return azure.trainer.create_images_from_files.call_args.args[1].images


# train.py


def test_train_uses_configured_endpoint_and_key(azure):
    train.train_model()

    endpoint, credentials = azure.created["trainer"]
    assert endpoint == FAKE_ENV["CUSTOM_VISION_TRAINING_ENDPOINT"]
    assert credentials.in_headers == {"Training-key": "fake-training-key"}


def test_train_never_deletes_projects(azure):
    azure.trainer.get_projects.return_value = [SimpleNamespace(id="old", name="Old")]

    train.train_model()

    azure.trainer.unpublish_iteration.assert_not_called()
    azure.trainer.delete_project.assert_not_called()


def test_train_creates_uniquely_named_multilabel_project_and_both_tags(azure):
    train.train_model()
    train.train_model()

    first, second = azure.trainer.create_project.call_args_list
    assert first.args[0].startswith("CustomVisionProject-")
    assert first.args[0] != second.args[0]
    assert first.kwargs == {"classification_type": "Multilabel"}
    tags = [c.args[1] for c in azure.trainer.create_tag.call_args_list[:2]]
    assert tags == ["Rice", "Bird"]


@pytest.mark.parametrize("tag_folder", ["Rice", "Bird"])
def test_train_uploads_every_training_image_with_its_tag(azure, tag_folder):
    train.train_model()

    on_disk = {p.name: p.read_bytes() for p in (IMAGES / tag_folder).glob("*.jpg")}
    uploaded = {
        e.name: e.contents for e in uploaded_images(azure) if e.tag_ids == [f"tag-{tag_folder}"]
    }
    assert uploaded == on_disk
    assert len(uploaded_images(azure)) <= 64


def test_train_logs_failed_images(azure, caplog):
    azure.trainer.create_images_from_files.return_value = SimpleNamespace(
        is_batch_successful=False,
        images=[
            SimpleNamespace(source_url="good.jpg", status="OK"),
            SimpleNamespace(source_url="bad.jpg", status="ErrorImageFormat"),
        ],
    )

    with caplog.at_level(logging.INFO):
        train.train_model()

    assert "bad.jpg failed with status: ErrorImageFormat" in caplog.text
    assert "good.jpg" not in caplog.text


def test_train_trains_once_and_polls_until_completed(azure):
    azure.trainer.get_iteration.side_effect = [iteration("Training"), iteration("Completed")]

    train.train_model()

    azure.trainer.train_project.assert_called_once_with("proj-1")
    assert azure.trainer.get_iteration.call_count == 2


def test_train_publishes_and_saves_the_project_id(azure):
    train.train_model()

    azure.trainer.publish_iteration.assert_called_once_with(
        "proj-1", "iter-1", "classifyModel", "fake-resource-id"
    )
    assert config.PROJECT_ID == "proj-1"
    assert config.PROJECT_ID == "proj-1"
    azure.predictor.classify_image.assert_not_called()


def test_failed_training_does_not_publish_or_replace_saved_model(azure):
    save_model(azure, "earlier-project")
    azure.trainer.get_iteration.return_value = iteration("Failed")

    with pytest.raises(RuntimeError, match="Training ended with status: Failed"):
        train.train_model()

    azure.trainer.publish_iteration.assert_not_called()
    assert config.PROJECT_ID == "earlier-project"


# predict.py


def test_predict_classifies_each_test_image_without_training(azure, caplog):
    save_model(azure)

    with caplog.at_level(logging.INFO):
        predict.predict_test_images()

    sent = [c.args for c in azure.predictor.classify_image.call_args_list]
    expected = [("proj-1", "classifyModel", p.read_bytes()) for p in TEST_IMAGES]
    assert sent == expected
    assert "Tag: Rice, Probability: 0.99" in caplog.text
    assert "trainer" not in azure.created
    endpoint, credentials = azure.created["predictor"]
    assert endpoint == FAKE_ENV["CUSTOM_VISION_PREDICTION_ENDPOINT"]
    assert credentials.in_headers == {"Prediction-key": "fake-prediction-key"}


def test_predict_without_a_trained_model_stops_with_a_message(azure):
    with pytest.raises(RuntimeError, match="No trained model found"):
        predict.predict_test_images()

    azure.predictor.classify_image.assert_not_called()


@pytest.mark.parametrize(
    "rice_probability, bird_probability, expected_result",
    [
        (0.95, 0.10, "Rice"),
        (0.10, 0.95, "Bird"),
        (0.90, 0.85, "Rice, Bird"),
        (0.30, 0.20, "none"),
        (0.80, 0.10, "Rice"),
        (0.799, 0.10, "none"),
    ],
)
def test_result_lists_tags_at_or_above_threshold(
    azure, caplog, rice_probability, bird_probability, expected_result
):
    save_model(azure)
    azure.predictor.classify_image.return_value = SimpleNamespace(
        predictions=[
            SimpleNamespace(tag_name="Rice", probability=rice_probability),
            SimpleNamespace(tag_name="Bird", probability=bird_probability),
        ]
    )

    with caplog.at_level(logging.INFO):
        predict.predict_test_images()

    results = [m for m in caplog.messages if m.startswith("Result for ")]
    assert results == [f"Result for {p.name}: {expected_result}" for p in TEST_IMAGES]


def test_predict_ignores_ds_store(azure, monkeypatch, tmp_path):
    (tmp_path / "Test").mkdir()
    (tmp_path / "Test" / ".DS_Store").write_bytes(b"finder metadata")
    (tmp_path / "Test" / "photo.jpg").write_bytes(b"photo")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path)
    save_model(azure)

    predict.predict_test_images()

    azure.predictor.classify_image.assert_called_once_with("proj-1", "classifyModel", b"photo")


# main.py


@pytest.fixture
def answers(azure, monkeypatch):
    """Type these answers at main.py's questions, in order. The first starts training."""
    azure.trainer.get_projects.return_value = [SimpleNamespace(id="proj-1", name="New")]
    azure.trainer.get_iterations.return_value = [
        iteration("Completed", publish_name="classifyModel")
    ]
    typed = ["yes"]
    monkeypatch.setattr("builtins.input", lambda prompt_text: typed.pop(0))
    return typed


def test_main_predicts_without_asking_then_deletes_on_yes(azure, answers):
    answers.append("yes")

    main.main()

    assert azure.predictor.classify_image.call_count == len(TEST_IMAGES)
    azure.trainer.unpublish_iteration.assert_called_once_with("proj-1", "iter-1")
    azure.trainer.delete_project.assert_called_once_with("proj-1")


def test_main_keeps_the_project_on_no(azure, answers, caplog):
    answers.append("no")

    with caplog.at_level(logging.INFO):
        main.main()

    assert azure.predictor.classify_image.call_count == len(TEST_IMAGES)
    azure.trainer.delete_project.assert_not_called()
    assert "Project not deleted." in caplog.messages
    assert config.PROJECT_ID == "proj-1"


def test_main_predicts_without_training_when_given_a_project_id(azure, answers):
    # Don't train, type the ID of an already trained project, then keep that project
    answers[:] = ["no", "existing-project", "no"]

    main.main()

    assert answers == []
    azure.trainer.create_project.assert_not_called()
    azure.trainer.train_project.assert_not_called()
    azure.trainer.publish_iteration.assert_not_called()
    sent = [c.args for c in azure.predictor.classify_image.call_args_list]
    assert sent == [("existing-project", "classifyModel", p.read_bytes()) for p in TEST_IMAGES]
    azure.trainer.delete_project.assert_not_called()


def test_main_repeats_the_question_until_yes_or_no(azure, answers):
    answers.extend(["", "y", "maybe", " No "])

    main.main()

    assert answers == []
    azure.trainer.delete_project.assert_not_called()


def test_main_logs_a_training_failure_and_stops(azure, answers, caplog):
    azure.trainer.get_iteration.return_value = iteration("Failed")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exit_info:
        main.main()

    assert exit_info.value.code == 1
    assert_failure_logged(caplog, "Training failed.", "Training ended with status: Failed")
    assert caplog.messages[-1] == "Exiting program."
    azure.predictor.classify_image.assert_not_called()
    azure.trainer.delete_project.assert_not_called()


def test_main_does_not_delete_when_prediction_fails(azure, answers, caplog):
    azure.predictor.classify_image.side_effect = RuntimeError("service unavailable")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as exit_info:
        main.main()

    assert exit_info.value.code == 1
    assert_failure_logged(caplog, "Prediction failed.", "service unavailable")
    assert caplog.messages[-1] == "Exiting program."
    azure.trainer.delete_project.assert_not_called()


def test_main_loads_settings_before_training(azure, answers, monkeypatch):
    # train_model() does not load them itself, so main.py has to do it first
    answers.append("no")
    loaded = []
    monkeypatch.setattr(config, "load_dotenv", lambda *ignored_args, **ignored_kwargs: loaded.append(True))
    azure.trainer.create_project.side_effect = lambda project_name, **ignored_kwargs: (
        SimpleNamespace(id="proj-1", name=project_name) if loaded else pytest.fail("not loaded")
    )

    main.main()

    azure.trainer.create_project.assert_called_once()


def assert_failure_logged(caplog, message, error_text):
    """The failed step is logged once, as an error, with the exception and traceback."""
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert record.getMessage() == message
    assert error_text in str(record.exc_info[1])
    assert record.exc_info[2] is not None


@pytest.mark.parametrize(
    "failing_call, step",
    [
        ("create_project", "Training"),
        ("create_images_from_files", "Training"),
        ("publish_iteration", "Training"),
        ("delete_project", "Cleanup"),
    ],
)
def test_main_logs_azure_errors_with_the_failed_step(azure, answers, caplog, failing_call, step):
    answers.append("yes")
    getattr(azure.trainer, failing_call).side_effect = ValueError("Azure said no")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit):
        main.main()

    assert_failure_logged(caplog, f"{step} failed.", "Azure said no")


def test_main_logs_a_missing_project_during_cleanup(azure, answers, caplog):
    answers.append("yes")
    azure.trainer.get_projects.return_value = []

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit):
        main.main()

    assert_failure_logged(caplog, "Cleanup failed.", "No project with ID proj-1")


# cleanup.py


@pytest.fixture
def two_projects(azure):
    azure.trainer.get_projects.return_value = [
        SimpleNamespace(id="id-a", name="Alpha"),
        SimpleNamespace(id="id-b", name="Beta"),
    ]
    azure.trainer.get_iterations.return_value = [
        iteration("Completed", iteration_id="published", publish_name="model"),
        iteration("Completed", iteration_id="draft"),
    ]
    return azure


def assert_nothing_deleted(azure):
    azure.trainer.unpublish_iteration.assert_not_called()
    azure.trainer.delete_project.assert_not_called()


def test_cleanup_lists_projects_and_deletes_only_the_saved_one(two_projects, capsys):
    save_model(two_projects, "id-a")

    cleanup.cleanup()

    out = capsys.readouterr().out
    assert "id-a  Alpha" in out
    assert "id-b  Beta" in out
    two_projects.trainer.unpublish_iteration.assert_called_once_with("id-a", "published")
    two_projects.trainer.delete_project.assert_called_once_with("id-a")
    names = [c[0] for c in two_projects.trainer.method_calls]
    assert names.index("unpublish_iteration") < names.index("delete_project")


@pytest.mark.parametrize("saved_id", ["", "missing"])
def test_cleanup_stops_when_the_saved_id_matches_no_project(two_projects, capsys, saved_id):
    save_model(two_projects, saved_id)

    with pytest.raises(RuntimeError, match="No project with ID"):
        cleanup.cleanup()

    assert "id-a  Alpha" in capsys.readouterr().out
    assert_nothing_deleted(two_projects)
