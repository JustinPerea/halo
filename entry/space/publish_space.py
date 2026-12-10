"""Stage the Space folder, publish it to the private Space, and read it back from the Space host.

  publish_space.py stage --out DIR [--no-train-text] [--inline-data] [--export DIR | --export-root DIR]
                         [--runs DIR --pin FILE --hub FILE --choice FILE --projection-meta FILE --judge-check FILE]
                         [--overlap FILE --scan-reviewed FILE --loss FILE] [--manifest FILE --description FILE ...]
  publish_space.py publish --stage DIR --record PATH
  publish_space.py readback --stage DIR --record PATH

The Space is created private and stays private: every write is bracketed by a read that stops unless it is private.
The token comes from the environment (the key wrapper); nothing here prints it or changes visibility.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit

import httpx
import yaml
from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import RepositoryNotFoundError

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import build_numbers  # noqa: E402
import writeup  # noqa: E402
from local_paths import find_local_path  # noqa: E402
from cards.publish_adapter import PublishError, read_json  # noqa: E402
from eval import judge_check  # noqa: E402

REPO = "JustinGoodMachines/feeling-lines-field"
CACHE = os.path.expanduser("~/.cache/halo-vis")
FRESH_STATIC = {".gitattributes", "README.md", "index.html", "style.css"}
KEEP_REMOTE = {".gitattributes"}
TOKEN_SHAPE = re.compile(rb"hf_\w{20,}|Bearer ")
# The Space host adds this one script to index.html when it serves it.
HOST_INJECTION = re.compile(rb"<script>window\.huggingface=.*?</script>", re.S)
PAGE_STYLE = "style.css"
PAGE_DATA = ("palette.json", "encoding.json")  # page inputs that travel with the data files
# The export files the page reads, with every attr_ file; the stage ships these and no other export file.
PAGE_EXPORT = ("positions.f32", "ids.json", "text_eval.json")
MANIFEST = "space-build.json"
RUNTIME_FAILED = {"CONFIG_ERROR", "BUILD_ERROR", "RUNTIME_ERROR", "NO_APP_FILE"}

# The writeup's sources the stage reads under options of its own: the staged encoding, --judge-check, --vendor-pin.
WRITEUP_OPTIONS = tuple(name for name in writeup.default_paths() if name not in ("encoding", "judge_check", "vendor"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha512_integrity(data: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def load_tarball(pin: dict, cache_dir: str) -> bytes:
    """The pinned tarball's bytes, from the cache when its integrity matches, else fetched once and cached."""
    path = os.path.join(cache_dir, f"{pin['package']}-{pin['version']}.tgz")
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        if sha512_integrity(data) == pin["integrity"]:
            return data
    try:
        with urllib.request.urlopen(pin["tarball_url"], timeout=120) as r:  # noqa: S310 (pinned https URL)
            data = r.read()
    except OSError as e:
        raise PublishError(f"could not fetch {pin['tarball_url']}: {e}") from e
    if sha512_integrity(data) != pin["integrity"]:
        raise PublishError(f"{pin['tarball_url']} does not match the pinned sha512 integrity")
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return data


def vendor_files(pin: dict, cache_dir: str) -> dict:
    """Base name to bytes for each pinned member, every one checked for size and sha256; raises on any mismatch."""
    data = load_tarball(pin, cache_dir)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member, want in pin["files"].items():
            try:
                blob = tar.extractfile(member).read()
            except (KeyError, AttributeError) as e:
                raise PublishError(f"{member} is missing from the pinned tarball") from e
            if len(blob) != want["bytes"] or sha256_hex(blob) != want["sha256"]:
                raise PublishError(f"{member} does not match the pinned size and sha256")
            out[os.path.basename(member)] = blob
    return out


def read_names(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [ln.strip().lower().encode() for ln in f if ln.strip()]


BINARY_SUFFIXES = (".f32", ".u8", ".u16")  # packed numbers: a two-byte marker turns up in them by chance


def scan_stage(folder: str, names: list) -> list:
    """Problems found in any staged file: a forbidden name (case-insensitive), a token-shaped string or a local path."""
    problems = []
    for root, _, files in os.walk(folder):
        for fn in files:
            p = os.path.join(root, fn)
            with open(p, "rb") as f:
                blob = f.read()
            rel = os.path.relpath(p, folder)
            low = blob.lower()
            if any(n in low for n in names):
                problems.append(f"{rel}: a forbidden name")
            if TOKEN_SHAPE.search(blob):
                problems.append(f"{rel}: a token-shaped string")
            if not fn.endswith(BINARY_SUFFIXES) and find_local_path(blob):
                problems.append(f"{rel}: a local path")
    return problems


def export_folder(args) -> str:
    if args.export:
        return args.export
    return os.path.join(args.export_root, "export-notrain" if args.no_train_text else "export")


def read_export(folder: str, no_train_text: bool) -> dict:
    """File name to bytes for schema.json and every file it lists, each checked against its sha256 and size."""
    schema_path = os.path.join(folder, "schema.json")
    with open(schema_path, "rb") as f:
        schema_bytes = f.read()
    files = json.loads(schema_bytes)["files"]
    if no_train_text and (os.path.exists(os.path.join(folder, "text_train.json")) or "text_train.json" in files):
        raise PublishError(f"{folder} holds text_train.json; a no-train-text stage reads the build without it")
    out = {"schema.json": schema_bytes}
    for name, meta in files.items():
        with open(os.path.join(folder, name), "rb") as f:
            blob = f.read()
        if sha256_hex(blob) != meta["sha256"] or len(blob) != meta["bytes"]:
            raise PublishError(f"{name} does not match schema.json (sha256 or size)")
        out[name] = blob
    return out


def is_page_input(name: str) -> bool:
    return name in PAGE_EXPORT or name.startswith("attr_")


def page_export(export: dict) -> dict:
    """The export files the page reads, and a schema.json whose file list names only those; raises if one is missing."""
    schema = json.loads(export["schema.json"])
    missing = [name for name in PAGE_EXPORT if name not in schema["files"]]
    if missing:
        raise PublishError(f"the export has no {', '.join(missing)}, which the page reads")
    schema["files"] = {name: meta for name, meta in schema["files"].items() if is_page_input(name)}
    shipped = {name: export[name] for name in schema["files"]}
    shipped["schema.json"] = (json.dumps(schema, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    return shipped


def inline_payload(files: dict) -> bytes:
    """data.js: a classic script that sets globalThis.__spaceData, JSON files as text and the rest as base64."""
    payload = {}
    for name, blob in files.items():
        if name.endswith(".json"):
            payload[name] = {"enc": "text", "data": blob.decode("utf-8")}
        else:
            payload[name] = {"enc": "base64", "data": base64.b64encode(blob).decode()}
    return ("globalThis.__spaceData = " + json.dumps(payload, separators=(",", ":")) + ";\n").encode()


def git_head(folder: str) -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def prepare_out(out: str) -> None:
    """Empty OUT, which may only be missing, empty, or an earlier stage (it holds space-build.json)."""
    if os.path.exists(out):
        if os.listdir(out) and not os.path.exists(os.path.join(out, MANIFEST)):
            raise PublishError(f"{out} is not empty and is not an earlier stage; refusing to clear it")
        shutil.rmtree(out)
    os.makedirs(out)


def write_file(root: str, rel: str, blob: bytes) -> None:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)


def numbers_bytes(args, export_dir: str) -> bytes:
    """numbers.json built from the run files named by the stage options (no Hub call)."""
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "numbers.json")
        try:
            build_numbers.build(export_dir, args.runs, args.pin, args.hub, args.choice, args.projection_meta, target,
                                args.judge_check, args.root, args.overlap, args.scan_reviewed, args.loss)
        except build_numbers.NumbersError as e:
            raise PublishError(f"numbers.json was not built: {e}") from e
        with open(target, "rb") as f:
            return f.read()


def writeup_files(args, numbers: bytes) -> dict:
    """README.md and writeup.html as {name: bytes}, rendered from the staged numbers.json and encoding.json."""
    paths = {**writeup.default_paths(), "encoding": os.path.join(args.source, "encoding.json"),
             "judge_check": args.judge_check, "vendor": args.vendor_pin,
             **{name: getattr(args, name) for name in WRITEUP_OPTIONS}}
    try:
        readme, page = writeup.render_pair(writeup.load_inputs(paths, json.loads(numbers)))
    except (writeup.WriteupError, judge_check.JudgeCheckError, KeyError, ValueError, OSError, yaml.YAMLError) as e:
        raise PublishError(f"the writeup was not rendered: {e}") from e
    return {"README.md": readme.encode(), "writeup.html": page.encode()}


def stage(args) -> dict:
    """Build the Space folder; raises PublishError (and leaves no upload-ready claim) on any mismatch or scan hit."""
    out = os.path.abspath(args.out)
    pin = read_json(args.vendor_pin)
    vendored = vendor_files(pin, args.vendor_cache)
    export = page_export(read_export(export_folder(args), args.no_train_text))
    for name in PAGE_DATA:
        path = os.path.join(args.source, name)
        if not os.path.isfile(path):
            raise PublishError(f"{args.source} has no {name}")
        with open(path, "rb") as f:
            export[name] = f.read()
    export["numbers.json"] = numbers_bytes(args, export_folder(args))
    texts = writeup_files(args, export["numbers.json"])
    prepare_out(out)
    page = {}
    for name in sorted(os.listdir(args.source)):
        path = os.path.join(args.source, name)
        if os.path.isfile(path) and (name == "index.html" or name == PAGE_STYLE or name.endswith(".js")):
            with open(path, "rb") as f:
                page[name] = f.read()
    if "index.html" not in page:
        raise PublishError(f"{args.source} has no index.html")
    build = "inline" if args.inline_data else ("notrain" if args.no_train_text else "default")
    if args.inline_data:
        tag = b'<script type="module" src="./app.js"></script>'
        if tag not in page["index.html"]:
            raise PublishError("index.html has no module script tag for ./app.js to put data.js before")
        page["index.html"] = page["index.html"].replace(tag, b'<script src="./data.js"></script>\n' + tag)
        page["data.js"] = inline_payload(export)
    for name, blob in page.items():
        write_file(out, name, blob)
    for name, blob in vendored.items():
        write_file(out, f"vendor/three/{name}", blob)
    if not args.inline_data:
        for name, blob in export.items():
            write_file(out, f"data/{name}", blob)
    for name, blob in texts.items():
        write_file(out, name, blob)
    listing = {}
    for root, _, files in os.walk(out):
        for fn in files:
            p = os.path.join(root, fn)
            with open(p, "rb") as f:
                blob = f.read()
            listing[os.path.relpath(p, out)] = {"sha256": sha256_hex(blob), "bytes": len(blob)}
    manifest = {"repo": REPO, "build": build, "git_head": git_head(args.source), "files": dict(sorted(listing.items()))}
    write_file(out, MANIFEST, (json.dumps(manifest, indent=1) + "\n").encode())
    problems = scan_stage(out, read_names(args.names))
    if problems:
        raise PublishError("the stage holds " + "; ".join(problems))
    return manifest


def space_private(api, repo: str):
    info = api.space_info(repo)
    if info.private is not True:
        raise PublishError(f"{repo} is not private; nothing more is written to it")
    return info


def remote_files(info) -> set:
    return {s.rfilename for s in info.siblings}


def check_claim(api, repo: str, record: dict) -> tuple:
    """(info, created) after checking the Space is ours: missing (created now), ours by manifest, or still fresh."""
    try:
        info = api.space_info(repo)
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type="space", space_sdk="static", private=True, exist_ok=False)
        info = space_private(api, repo)
        fresh = sorted(remote_files(info))
        if not set(fresh) <= FRESH_STATIC:
            raise PublishError(f"{repo} was created holding {fresh}, more than a fresh static Space")
        return info, {"fresh_files": fresh}
    if info.private is not True:
        raise PublishError(f"{repo} exists and is not private")
    files = remote_files(info)
    if MANIFEST in files:
        path = api.hf_hub_download(repo, MANIFEST, repo_type="space")
        if read_json(path).get("repo") != REPO:
            raise PublishError(f"{repo} holds a {MANIFEST} for another repo")
        return info, None
    fresh = set(record.get("created", {}).get("fresh_files", []))
    if fresh and files <= fresh:
        return info, None
    raise PublishError(f"{repo} exists and holds {sorted(files)} without this script's {MANIFEST}")


def wait_running(api, repo: str, timeout: float, interval: float, sleep=time.sleep) -> str:
    deadline = time.monotonic() + timeout
    while True:
        raw = api.get_space_runtime(repo).stage
        stage_name = getattr(raw, "value", raw)
        print(f"space runtime stage: {stage_name}")
        if stage_name == "RUNNING":
            return stage_name
        if stage_name in RUNTIME_FAILED:
            raise PublishError(f"{repo} runtime stage is {stage_name}")
        if time.monotonic() > deadline:
            raise PublishError(f"{repo} did not reach RUNNING in {timeout}s (last stage {stage_name})")
        sleep(interval)


def read_record(path: str) -> dict:
    return read_json(path) if os.path.exists(path) else {}


def save_record(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")


def probe_names(manifest: dict) -> tuple:
    """(index file, binary file) the readback compares: the data file the build serves."""
    binary = "data.js" if manifest["build"] == "inline" else "data/positions.f32"
    return "index.html", binary


def publish(stage_dir: str, record_path: str, repo: str = REPO, api=None, timeout: float = 300.0,
            interval: float = 5.0, sleep=time.sleep) -> dict:
    """Create or reuse the private Space and upload the stage folder; returns the upload record entry."""
    if repo != REPO:
        raise PublishError(f"this script publishes only {REPO}, not {repo}")
    if api is None:
        api = HfApi()
    manifest = read_json(os.path.join(stage_dir, MANIFEST))
    if manifest.get("repo") != REPO:
        raise PublishError(f"{stage_dir}/{MANIFEST} is for {manifest.get('repo')}")
    for rel, meta in manifest["files"].items():
        with open(os.path.join(stage_dir, rel), "rb") as f:
            if sha256_hex(f.read()) != meta["sha256"]:
                raise PublishError(f"{rel} changed since it was staged")
    rec = read_record(record_path)
    rec["repo"] = REPO
    info, created = check_claim(api, repo, rec)
    if created is not None:
        rec["created"] = created
        rec.setdefault("uploads", [])
        save_record(record_path, rec)
    private_before = space_private(api, repo).private
    stage_names = set(manifest["files"]) | {MANIFEST}
    delete = sorted(remote_files(api.space_info(repo)) - stage_names - KEEP_REMOTE)
    commit = api.upload_folder(repo_id=repo, repo_type="space", folder_path=stage_dir,
                               commit_message=f"Upload the {manifest['build']} build", delete_patterns=delete or None)
    private_after = space_private(api, repo).private
    runtime = wait_running(api, repo, timeout, interval, sleep)
    index, binary = probe_names(manifest)
    match = True
    for rel in (index, binary):
        got = api.hf_hub_download(repo, rel, repo_type="space")
        with open(got, "rb") as f:
            match = match and sha256_hex(f.read()) == manifest["files"][rel]["sha256"]
    with open(os.path.join(stage_dir, MANIFEST), "rb") as f:
        manifest_sha = sha256_hex(f.read())
    entry = {"build": manifest["build"], "commit": getattr(commit, "oid", str(commit)),
             "stage_manifest_sha256": manifest_sha, "private_before": private_before,
             "private_after": private_after, "runtime_stage": runtime, "hub_download_sha_match": match,
             "readback": None}
    rec.setdefault("uploads", []).append(entry)
    save_record(record_path, rec)
    return entry


def decide(index_status: int, index_match: bool, binary_status: int, binary_match: bool) -> str:
    """fetch: both served as staged; inline: only the page is; inconclusive: not even the page."""
    if index_status == 200 and index_match:
        return "fetch" if binary_status == 200 and binary_match else "inline"
    return "inconclusive"


def readback(stage_dir: str, record_path: str, api=None, client=None, token: str | None = None) -> dict:
    """Fetch index.html and the data file from the Space host with the bearer token and compare sha256.

    Redirects are not followed: a data file the host answers with a redirect to another origin is one the page's
    connect-src 'self' would refuse, so it counts as not served.
    """
    if api is None:
        api = HfApi()
    manifest = read_json(os.path.join(stage_dir, MANIFEST))
    rec = read_record(record_path)
    if not rec.get("uploads"):
        raise PublishError(f"{record_path} holds no upload to read back")
    info = space_private(api, REPO)
    host = f"https://{info.subdomain}.static.hf.space"
    token = token or get_token()
    if not token:
        raise PublishError("no Hub token in the environment")
    client = client or httpx.Client(follow_redirects=False, timeout=60)
    index, binary = probe_names(manifest)
    got, redirect_host = {}, None
    for rel in (index, binary):
        r = client.get(f"{host}/{rel}", headers={"Authorization": f"Bearer {token}"})
        body, injected = HOST_INJECTION.subn(b"", r.content, count=1) if rel == index else (r.content, 0)
        got[rel] = (r.status_code, r.status_code == 200 and sha256_hex(body) == manifest["files"][rel]["sha256"], injected)
        if 300 <= r.status_code < 400 and rel == binary:
            redirect_host = urlsplit(r.headers.get("location", "")).netloc
    result = {"host": host, "index_status": got[index][0], "binary_status": got[binary][0],
              "index_sha_match": got[index][1], "binary_sha_match": got[binary][1],
              "index_host_injection": bool(got[index][2]), "binary_redirect_host": redirect_host}
    result["outcome"] = decide(result["index_status"], result["index_sha_match"],
                               result["binary_status"], result["binary_sha_match"])
    rec["uploads"][-1]["readback"] = result
    save_record(record_path, rec)
    return result


def main(argv=None, api=None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--out", required=True)
    s.add_argument("--export")
    s.add_argument("--export-root", default=os.path.join(CACHE, "viz"))
    s.add_argument("--no-train-text", action="store_true")
    s.add_argument("--inline-data", action="store_true")
    s.add_argument("--source", default=HERE)
    s.add_argument("--vendor-pin", default=os.path.join(HERE, "VENDOR.json"))
    s.add_argument("--vendor-cache", default=os.path.join(CACHE, "browsers", "vendor-cache"))
    s.add_argument("--names", default=os.path.join(CACHE, "forbidden-names.txt"))
    s.add_argument("--runs", default=os.path.join(CACHE, "runs", "eval-1"))
    s.add_argument("--pin", default=os.path.join(CACHE, "inputs", "feeling-lines-sft", "PIN.json"))
    s.add_argument("--hub", default=os.path.join(CACHE, "runs", "train-1", "hub.json"))
    s.add_argument("--choice", default=os.path.join(CACHE, "runs", "curve-1", "choice.json"))
    s.add_argument("--projection-meta", default=os.path.join(CACHE, "viz", "projection-v1", "meta.json"))
    s.add_argument("--judge-check", default=judge_check.JUDGE_CHECK_PATH)
    s.add_argument("--root", default=CACHE, help="the run root; numbers.json sources are written relative to it")
    s.add_argument("--overlap", default=os.path.join(CACHE, "reports", "phase-2-overlap.json"))
    s.add_argument("--scan-reviewed", default=os.path.join(CACHE, "viz", "scan-reviewed.json"))
    s.add_argument("--loss", default=os.path.join(CACHE, "runs", "train-1", "loss_per_step.json"))
    for name, path in writeup.default_paths().items():
        if name in WRITEUP_OPTIONS:
            s.add_argument(f"--{name.replace('_', '-')}", default=path, help="a source of the writeup")
    for name in ("publish", "readback"):
        p = sub.add_parser(name)
        p.add_argument("--stage", required=True)
        p.add_argument("--record", default=os.path.join(CACHE, "viz", "space-hub.json"))
        p.add_argument("--repo", default=REPO)
    args = ap.parse_args(argv)
    try:
        if args.mode == "stage":
            manifest = stage(args)
            print(f"STAGE_OK {manifest['build']} {len(manifest['files'])} files {args.out}")
        elif args.mode == "publish":
            out = publish(args.stage, args.record, args.repo, api)
            print(json.dumps({k: v for k, v in out.items() if k != "readback"}, indent=1))
        else:
            out = readback(args.stage, args.record, api, client)
            print(json.dumps(out, indent=1))
    except (PublishError, OSError, KeyError, ValueError) as e:
        print(f"publish_space: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
