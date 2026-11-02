import hashlib
import zipfile

import pytest

from bright_al.fetch import HttpRangeFile, download, md5_of, remote_zip


def test_range_file_reads_and_seeks(server):
    root, url = server
    (root / "blob.bin").write_bytes(bytes(range(256)) * 40)
    f = HttpRangeFile(f"{url}/blob.bin")
    assert f.size == 10240
    f.seek(250)
    buf = bytearray(10)
    assert f.readinto(buf) == 10 and bytes(buf) == bytes([250, 251, 252, 253, 254, 255, 0, 1, 2, 3])


def test_remote_zip_member_matches_local(server):
    root, url = server
    with zipfile.ZipFile(root / "a.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pre-event/t_00000001_pre_disaster.tif", b"x" * 5000)
        z.writestr("pre-event/t_00000002_pre_disaster.tif", b"y" * 300)
    with remote_zip(f"{url}/a.zip", buffer=1024) as z:
        assert z.read("pre-event/t_00000002_pre_disaster.tif") == b"y" * 300
        assert {i.file_size for i in z.infolist()} == {5000, 300}


def test_download_assembles_parts_and_checks_md5(server, tmp_path_factory):
    root, url = server
    payload = bytes(range(256)) * 3001
    (root / "ckpt.pth").write_bytes(payload)
    md5 = hashlib.md5(payload).hexdigest()
    dest = tmp_path_factory.mktemp("out") / "ckpt.pth"
    assert download(f"{url}/ckpt.pth", dest, md5, parts=5, chunk=10_000) > 0
    assert md5_of(dest) == md5
    assert download(f"{url}/ckpt.pth", dest, md5) is None  # already present: skipped
    with pytest.raises(IOError):
        download(f"{url}/ckpt.pth", dest.with_name("bad.pth"), "0" * 32, parts=2)
    assert not dest.with_name("bad.pth.part").exists()
