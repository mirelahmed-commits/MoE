"""Object stores for expert shards. The cache only needs get(key)->bytes.

LocalStore  : a directory (tests, and the local mock of S3)
S3Store     : real S3 through boto3 (the worker uses its instance role; staging uses a separate profile)
"""
import hashlib
import os
import time
from pathlib import Path


def shard_key(prefix: str, version: str, layer: int, expert: int) -> str:
    return f"{prefix}/{version}/layer_{layer:03d}/expert_{expert:03d}.safetensors"


def manifest_key(prefix: str, version: str, layer: int) -> str:
    return f"{prefix}/{version}/layer_{layer:03d}/manifest.json"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalStore:
    kind = "local"

    def __init__(self, root):
        self.root = Path(root)

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def put(self, key: str, data: bytes) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def exists(self, key: str) -> bool:
        return (self.root / key).exists()


class S3Store:
    kind = "s3"

    def __init__(self, bucket: str, region: str = "us-east-1", profile: str | None = None, client=None):
        self.bucket = bucket
        if client is None:
            import boto3
            from botocore.config import Config

            sess = boto3.Session(profile_name=profile, region_name=region) if profile else boto3.Session(region_name=region)
            client = sess.client("s3", config=Config(retries={"max_attempts": 4, "mode": "standard"},
                                                      max_pool_connections=32))
        self.client = client

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False


class SlowStore:
    """Test helper: wraps a store and adds a fixed latency per get (stand-in for S3 round trips)."""

    kind = "slow"

    def __init__(self, inner, delay_s: float):
        self.inner, self.delay_s = inner, delay_s

    def get(self, key):
        time.sleep(self.delay_s)
        return self.inner.get(key)

    def put(self, key, data):
        return self.inner.put(key, data)
