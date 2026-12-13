"""Install a pinned macOS ARM OpenMP runtime inside this project's venv only."""
import hashlib,io,json,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL='https://conda.anaconda.org/conda-forge/osx-arm64/llvm-openmp-15.0.5-h7cfbb63_0.tar.bz2'
SHA='df8d545338b3a895d5d010aa1d672d484006b4f3f406ff5146b18f51f3acd0ea'
data=urllib.request.urlopen(URL).read()
assert hashlib.sha256(data).hexdigest()==SHA
out=ROOT/'.venv/native';out.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(data),mode='r:bz2') as t:
    (out/'libomp.dylib').write_bytes(t.extractfile('lib/libomp.dylib').read())
(ROOT/'config/native_dependency.json').write_text(json.dumps(dict(url=URL,archive_sha256=SHA,library_sha256=hashlib.sha256((out/'libomp.dylib').read_bytes()).hexdigest(),version='15.0.5',scope='.venv/native'),indent=2))
print(out/'libomp.dylib')
