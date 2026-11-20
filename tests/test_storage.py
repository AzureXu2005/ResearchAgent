from pathlib import Path

import pytest

from research_agent.config import Settings
from research_agent.storage import FileStore


def test_private_object_reads_and_writes_do_not_create_local_copies(tmp_path):
    store = FileStore(Settings(_env_file=None, data_dir=tmp_path, oss_prefix="researchagent"))
    objects = {}

    class Bucket:
        def put_object(self, key, data, headers):
            assert headers["x-oss-object-acl"] == "private"
            objects[key] = data

        def get_object(self, key):
            import io

            return io.BytesIO(objects[key])

        def delete_object(self, key):
            objects.pop(key, None)

    store.bucket = Bucket()
    path = tmp_path / "skills" / "user-a" / "package.zip"
    store.put(path, b"original")
    assert list(objects) == ["researchagent/skills/user-a/package.zip"]
    assert not path.exists()
    assert store.read(path) == b"original"
    assert not path.exists()
    store.delete(path)
    assert not objects and not path.exists()
    with pytest.raises(ValueError):
        store.key(Path(tmp_path).parent / "outside.txt")
