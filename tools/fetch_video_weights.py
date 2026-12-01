"""Fetch official weights using the complete hashes pinned after initial HTTPS retrieval."""

import json
import urllib.request
from pathlib import Path
from video_event_highlights.data.protocol import sha256
from video_event_highlights.training.config import local_path


def main():
    root=Path(__file__).resolve().parents[1]
    records=json.loads((root/'configs/video-weights.json').read_text())
    for family in ('x3d_s','slowfast_r50'):
        info=records[family]; path=local_path(root,info['path']); path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            temporary=path.with_suffix('.download')
            urllib.request.urlretrieve(info['url'],temporary)
            if sha256(temporary)!=info['sha256']: raise ValueError('Downloaded weights checksum mismatch')
            temporary.replace(path)
        if sha256(path)!=info['sha256']: raise ValueError('Local weights checksum mismatch')
        print(f"Verified {family}: {info['sha256']}",flush=True)


if __name__=='__main__': main()
