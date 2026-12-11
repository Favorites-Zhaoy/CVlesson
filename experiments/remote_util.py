import os
import stat
import sys
import paramiko

DEFAULT_HOST = os.environ.get("CV_REMOTE_HOST", "")
DEFAULT_USER = os.environ.get("CV_REMOTE_USER", "")
DEFAULT_PASS = os.environ.get("CV_REMOTE_PASS", "")


def get_client(host=DEFAULT_HOST, user=DEFAULT_USER, password=DEFAULT_PASS):
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, username=user, password=password, timeout=15)
    return cli


def run_remote(cmd, host=DEFAULT_HOST, user=DEFAULT_USER, password=DEFAULT_PASS, timeout=1800):
    cli = get_client(host, user, password)
    try:
        _, out, err = cli.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", errors="replace")
        e = err.read().decode("utf-8", errors="replace")
        rc = out.channel.recv_exit_status()
        return rc, o, e
    finally:
        cli.close()


def sftp_makedirs(sftp, remote_dir):
    parts = remote_dir.replace("\\", "/").split("/")
    cur = ""
    for p in parts:
        if not p:
            cur = "/"
            continue
        cur = f"{cur.rstrip('/')}/{p}" if cur else p
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def upload_file(local_path, remote_path, host=DEFAULT_HOST, user=DEFAULT_USER, password=DEFAULT_PASS):
    cli = get_client(host, user, password)
    try:
        sftp = cli.open_sftp()
        rdir = os.path.dirname(remote_path.replace("\\", "/"))
        if rdir:
            sftp_makedirs(sftp, rdir)
        sftp.put(local_path, remote_path)
        sftp.close()
    finally:
        cli.close()


def upload_dir(local_dir, remote_dir, host=DEFAULT_HOST, user=DEFAULT_USER, password=DEFAULT_PASS):
    cli = get_client(host, user, password)
    try:
        sftp = cli.open_sftp()
        sftp_makedirs(sftp, remote_dir)
        for root, _, files in os.walk(local_dir):
            rel = os.path.relpath(root, local_dir).replace("\\", "/")
            r_sub = remote_dir if rel == "." else f"{remote_dir.rstrip('/')}/{rel}"
            sftp_makedirs(sftp, r_sub)
            for fn in files:
                sftp.put(os.path.join(root, fn), f"{r_sub}/{fn}")
        sftp.close()
    finally:
        cli.close()


def download_dir(remote_dir, local_dir, host=DEFAULT_HOST, user=DEFAULT_USER, password=DEFAULT_PASS):
    cli = get_client(host, user, password)
    try:
        sftp = cli.open_sftp()
        os.makedirs(local_dir, exist_ok=True)

        def _walk(rdir, ldir):
            os.makedirs(ldir, exist_ok=True)
            for entry in sftp.listdir_attr(rdir):
                rp = f"{rdir.rstrip('/')}/{entry.filename}"
                lp = os.path.join(ldir, entry.filename)
                if stat.S_ISDIR(entry.st_mode):
                    _walk(rp, lp)
                else:
                    sftp.get(rp, lp)

        _walk(remote_dir, local_dir)
        sftp.close()
    finally:
        cli.close()


if __name__ == "__main__":
    probe = r"""
bash -lc '
echo "=== PATH ==="
echo "$PATH"
echo "=== CONDA ==="
which conda || true
conda env list 2>/dev/null || true
echo "=== PYTHONS ==="
for py in $(ls ~/envs/*/bin/python ~/miniconda3/envs/*/bin/python ~/anaconda3/envs/*/bin/python /opt/conda/envs/*/bin/python $(which python3) 2>/dev/null | sort -u); do
  echo "PY: $py"
  "$py" -c "
import sys
info = [sys.version.split()[0]]
for m in [\"torch\", \"torchvision\", \"cv2\", \"sklearn\", \"skimage\", \"matplotlib\", \"timm\", \"open_clip\", \"transformers\", \"kornia\", \"segment_anything\"]:
    try:
        mod = __import__(m)
        v = getattr(mod, \"__version__\", \"OK\")
        if m == \"torch\":
            v += f\"(cuda={mod.cuda.is_available()})\"
        info.append(f\"{m}={v}\")
    except Exception:
        pass
print(\"  \" + \", \".join(info))
" 2>/dev/null || true
done
'
"""
    rc, o, e = run_remote(probe)
    print("RC:", rc)
    print(o)
    if e.strip():
        print("ERR:", e[:500])
