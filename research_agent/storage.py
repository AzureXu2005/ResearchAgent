"""Private upload originals stored in OSS when configured."""

from pathlib import Path


class StorageError(RuntimeError):
    pass


class FileStore:
    def __init__(self, settings):
        self.root = settings.data_dir.resolve()
        self.prefix = settings.oss_prefix.strip("/")
        self.bucket = None
        if settings.oss_access_key_id and settings.oss_access_key_secret:
            import oss2

            endpoint = settings.oss_endpoint
            if not endpoint.startswith("https://"):
                endpoint = "https://" + endpoint.removeprefix("http://")
            session = oss2.Session()
            session.session.trust_env = False
            self.bucket = oss2.Bucket(
                oss2.Auth(settings.oss_access_key_id, settings.oss_access_key_secret),
                endpoint,
                settings.oss_bucket,
                session=session,
                connect_timeout=30,
            )

    def key(self, path: Path) -> str:
        relative = path.resolve().relative_to(self.root)
        if relative.parts[0] not in {"uploads", "skills"}:
            raise ValueError("Unsupported storage category")
        return "/".join(part for part in (self.prefix, relative.as_posix()) if part)

    def put(self, path: Path, data: bytes):
        key = self.key(path)
        if self.bucket:
            try:
                self.bucket.put_object(key, data, headers={"x-oss-object-acl": "private"})
            except Exception:
                raise StorageError(
                    "OSS 上传失败，请检查 bucket 权限和网络；文件尚未保存。"
                ) from None
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def read(self, path: Path) -> bytes:
        key = self.key(path)
        if self.bucket:
            from oss2.exceptions import NoSuchKey

            try:
                with self.bucket.get_object(key) as remote:
                    return remote.read()
            except NoSuchKey:
                # 兼容尚未迁移的旧原件，读取过程中不会新建本地副本。
                pass
            except Exception:
                raise StorageError("OSS 读取失败，请检查 bucket 权限和网络。") from None
        return path.read_bytes()

    def delete(self, path: Path):
        key = self.key(path)
        if self.bucket:
            try:
                self.bucket.delete_object(key)
            except Exception:
                raise StorageError("OSS 删除失败，请稍后重试。") from None
        path.unlink(missing_ok=True)
