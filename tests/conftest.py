import pytest


@pytest.fixture(autouse=True)
def _data_board_home(tmp_path, monkeypatch):
    """Los espacios de trabajo (copias de CSV, chats) de los tests van a una carpeta temporal, nunca a ~/.data_board."""
    monkeypatch.setenv("DATA_BOARD_HOME", str(tmp_path / "home"))
