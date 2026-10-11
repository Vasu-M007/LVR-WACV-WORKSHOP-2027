"""Reads members of the official CLEVR v1.0 zip (https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip, 19.0 GB) with
HTTP range requests, without downloading the archive. Usage:
  clevr_fetch.py list <out_dir>                      # writes the member list (name, size) to <out_dir>/members.tsv
  clevr_fetch.py get <out_dir> <member> [<member>...] # extracts members into <out_dir>, keeping their paths"""
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        resp = urllib.request.urlopen(req, timeout=120)
        # the server must honour the range: HTTP 206, a matching Content-Range and exactly the requested length
        if resp.status != 206:
            raise IOError(f"range request not honoured (HTTP {resp.status}); refusing to read a full response")
        cr = resp.headers.get("Content-Range", "")
        if not cr.startswith(f"bytes {self.pos}-{end}/"):
            raise IOError(f"unexpected Content-Range {cr!r} for bytes {self.pos}-{end}")
        data = resp.read()
        if len(data) != end - self.pos + 1:
            raise IOError(f"short read: {len(data)} bytes for a {end - self.pos + 1}-byte range")
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    zf = zipfile.ZipFile(io.BufferedReader(RangeFile(URL), buffer_size=1 << 20))
    if cmd == "list":
        with open(os.path.join(out, "members.tsv"), "w") as fh:
            for zi in zf.infolist():
                fh.write(f"{zi.filename}\t{zi.file_size}\n")
        print(len(zf.infolist()), "members")
    else:
        for m in sys.argv[3:]:
            zf.extract(m, out)
            print("extracted", m, flush=True)
