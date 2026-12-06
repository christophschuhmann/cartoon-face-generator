"""Fetch the five test excerpts from the public LibriSpeech test-clean tar stream."""
import hashlib
from pathlib import Path
import sys
import tarfile
from urllib.request import urlopen

# The archive is streamed and discarded as soon as the last source is read.
# Only these individual public fixture files are retained.
CHECKSUMS = {
    '1320-122617-0012.flac': '6b5cd2c31ee61665ea0d81f2c76a1f2c32cb4f46e5ec5861bd9157e262785252',
    '5639-40744-0002.flac': '111c6b8b19d093736570bced344035b48f75c770aacc60103da9d9a20f904fb2',
    '5639-40744-0032.flac': 'ecba1c65406f3d2fdfe383a22385dfe19cc117b71b126817f5e20df791f22a50',
    '6930-75918-0005.flac': 'ccc0da025ef4f4596a4e70fbde291527d140364166d19d9bb516a48407b3491e',
    '6930-75918-0006.flac': '4bed112ebfdba58ec061abd3fe013f89946863e9c51e8a83b50a5eb7afb9ce65',
}
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
wanted = {name for name,sha in CHECKSUMS.items() if not (dest/name).is_file()
          or hashlib.sha256((dest/name).read_bytes()).hexdigest()!=sha}
if wanted:
    with urlopen('https://www.openslr.org/resources/12/test-clean.tar.gz',timeout=60) as response:
        with tarfile.open(fileobj=response,mode='r|gz') as archive:
            for info in archive:
                name=Path(info.name).name
                if name not in wanted: continue
                handle=archive.extractfile(info)
                if handle is None or info.size > 1048576: raise ValueError(name)
                data=handle.read()
                if hashlib.sha256(data).hexdigest()!=CHECKSUMS[name]: raise ValueError(name)
                (dest/name).write_bytes(data)
                wanted.remove(name)
                if not wanted:break
if wanted: raise RuntimeError(f'Missing fixtures: {wanted}')
