"""Télécharge une seule séquence de photos de CO3Dv2 (environ 10 Mo, et non l'archive entière).

    python data/download_co3d.py

Source : Reizenstein et al., « Common Objects in 3D », ICCV 2021, https://github.com/facebookresearch/co3d
Usage non commercial. Les photos ne sont pas prises par l'équipe et ne sont pas redistribuées dans Git.
"""
import argparse
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi

URL = "https://dl.fbaipublicfiles.com/co3dv2_231130/{}_001_singlesequence.zip"
CTX = ssl.create_default_context(cafile=certifi.where())


class RemoteFile(io.RawIOBase):
    """Fichier distant lu par morceaux : permet d'ouvrir un zip sans tout télécharger."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=30, context=CTX).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=60, context=CTX).read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--category", default="hydrant")
    p.add_argument("--sequence", default="411_56064_108483")
    p.add_argument("--n", type=int, default=80, help="nombre de photos, réparties sur toute la séquence")
    p.add_argument("--out", default="data/raw/photos")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} n'est pas vide : choisissez un autre dossier avec --out.")
    z = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL.format(a.category)), 1 << 20))
    names = sorted(n for n in z.namelist()
                   if n.startswith(f"{a.category}/{a.sequence}/images/") and n.endswith(".jpg"))
    n = min(a.n, len(names))
    for i in range(n):
        name = names[i * len(names) // n]
        (out / Path(name).name).write_bytes(z.read(name))
    print(n, "photos sur", len(names), "écrites dans", out)
