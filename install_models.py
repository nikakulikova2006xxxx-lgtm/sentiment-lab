"""Установка сохранённых моделей из Colab ZIP без ручной распаковки.

Usage:
    python install_models.py sentimentlab-v2-inference.zip
Работайте только с архивом, который получили из доверенного источника.
"""
import argparse
import zipfile
from pathlib import Path

ALLOWED = {
    "models/baseline_v2.joblib",
    "models/bert_v2/config.json",
    "models/bert_v2/model.safetensors",
    "models/bert_v2/tokenizer.json",
    "models/bert_v2/tokenizer_config.json",
    "models/bert_v2/vocab.txt",
    "models/bert_v2/special_tokens_map.json",
    "models/bert_v2/training_config.json",
}
REQUIRED = {
    "models/baseline_v2.joblib",
    "models/bert_v2/config.json",
    "models/bert_v2/model.safetensors",
    "models/bert_v2/tokenizer.json",
}

def install(path: str) -> None:
    archive = Path(path)
    if not archive.is_file():
        raise FileNotFoundError(f"Архив не найден: {archive}")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        missing = REQUIRED - names
        if missing:
            raise ValueError(f"В архиве отсутствуют файлы: {sorted(missing)}")
        for member in z.infolist():
            if member.is_dir() or member.filename not in ALLOWED:
                continue
            target = Path(member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as source, target.open("wb") as out:
                while data := source.read(1024 * 1024):
                    out.write(data)
            print(f"Установлен: {target}")
    print("Обе модели доступны. Запустите: streamlit run app.py")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Архив sentimentlab-v2-inference.zip")
    install(parser.parse_args().archive)
