"""Fetch only public official split lists, pinned to a resolved source commit."""

import json
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / ".cache/dataset-audit/reference"
    destination.mkdir(parents=True, exist_ok=True)
    api = "https://api.github.com/repos/SoccerNet/SoccerNet/commits/main"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "video-event-highlights-audit"}), timeout=30) as response:
        commit = json.load(response)["sha"]
    sources = {}
    for title in ("Train", "Valid", "Test"):
        name = f"SoccerNetGames{title}.json"
        url = f"https://raw.githubusercontent.com/SoccerNet/SoccerNet/{commit}/SoccerNet/data/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read()
        json.loads(content)
        (destination / name).write_bytes(content)
        sources[name] = url
    (destination / "provenance.json").write_text(json.dumps({"commit": commit, "urls": sources}, indent=2), encoding="utf-8")
    print(f"Saved three public split lists at commit {commit}")


if __name__ == "__main__":
    main()
