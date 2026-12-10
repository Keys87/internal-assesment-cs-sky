import pytest

from tests.helpers import FakeModel


@pytest.fixture
def install_fake_model(monkeypatch):
    from pipeline.stages import s3_score

    def install(replies: list) -> FakeModel:
        fake = FakeModel(replies)
        monkeypatch.setattr(s3_score, "_model", fake)
        return fake

    return install
