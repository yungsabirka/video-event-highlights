"""Resume the official Windows PyTorch wheel by byte ranges and verify its SHA256.

Fallback for connections where pip streams stall; uses only the standard library.
Run from the project root with .venv-dev/Scripts/python.exe.
"""

import concurrent.futures
import hashlib
import html
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

def main() -> None:
    root = Path(__file__).resolve().parents[1] / ".cache"
    name = 'torch-2.14.1+cu126-cp312-cp312-win_amd64.whl'
    url = 'https://download.pytorch.org/whl/cu126/' + name.replace('+', '%2B')
    page = urllib.request.urlopen('https://download.pytorch.org/whl/cu126/torch/', timeout=30).read().decode()
    links = [html.unescape(x) for x in re.findall(r'href="([^"]+)"', page)]
    links = [x for x in links if name in urllib.parse.unquote(x)]
    if len(links) != 1:
        raise RuntimeError('Cannot uniquely resolve official wheel hash')
    expected = links[0].split('#sha256=')[1]
    length = int(urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30).headers['Content-Length'])
    existing = root / 'downloads' / name
    if existing.exists() and existing.stat().st_size == length:
        with existing.open('rb') as source:
            actual = hashlib.file_digest(source, 'sha256').hexdigest()
        if actual == expected:
            (existing.parent / 'torch-download.json').write_text(json.dumps({'url':url,'sha256':actual,'size':length},indent=2))
            print(f'Reusing verified wheel: {existing}', flush=True)
            return
    parts = root / 'downloads/torch-parts'
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 16 * 1024 * 1024
    count = (length + chunk - 1) // chunk
    
    def fetch(index):
        start, stop = index * chunk, min((index + 1) * chunk, length) - 1
        path = parts / f'{index:04d}'
        if path.exists() and path.stat().st_size == stop - start + 1:
            return index
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{stop}'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{stop}/'):
                        raise RuntimeError('Server did not honor the exact byte range')
                    with path.with_suffix('.partial').open('wb') as target:
                        shutil.copyfileobj(response, target)
                if path.with_suffix('.partial').stat().st_size != stop - start + 1:
                    raise RuntimeError('Incomplete range')
                path.with_suffix('.partial').replace(path)
                return index
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1)
    
    print(f'Downloading {count} verified ranges, total {length} bytes', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as executor:
        for completed, future in enumerate(concurrent.futures.as_completed([executor.submit(fetch, i) for i in range(count)]), 1):
            future.result()
            if completed % 8 == 0 or completed == count:
                print(f'Completed {completed}/{count} ranges', flush=True)
    target = parts.parent / name
    with target.open('wb') as out:
        for index in range(count):
            with (parts / f'{index:04d}').open('rb') as source:
                shutil.copyfileobj(source, out)
    with target.open('rb') as source:
        actual = hashlib.file_digest(source, 'sha256').hexdigest()
    if actual != expected:
        raise RuntimeError('Official index SHA256 mismatch')
    (parts.parent / 'torch-download.json').write_text(json.dumps({'url':url,'sha256':actual,'size':length},indent=2))
    print(f'Verified SHA256 {actual}: {target}', flush=True)


if __name__ == "__main__":
    main()
