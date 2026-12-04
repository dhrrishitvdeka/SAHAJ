import shutil
import tempfile
import urllib.request
import zipfile
from hashlib import file_digest
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
ASSETS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
}
SHA256 = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}


def verified(path: Path, name: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == SHA256[name]


def download() -> None:
    MODELS.mkdir(exist_ok=True)
    for name, url in ASSETS.items():
        target = MODELS / name
        if verified(target, name):
            print(f"Available: {target}")
            continue
        with tempfile.NamedTemporaryFile(dir=MODELS, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                temp.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            if not verified(temp, name):
                raise ValueError(f"Unexpected SHA-256 digest for {name}")
            with zipfile.ZipFile(temp) as archive:
                if archive.testzip():
                    raise ValueError(f"Incomplete model: {name}")
            temp.replace(target)
            print(f"Downloaded: {target}")
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    download()
