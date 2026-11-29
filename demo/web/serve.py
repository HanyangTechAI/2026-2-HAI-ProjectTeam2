"""
demo/web/serve.py

페달 모양 데모 페이지(정적 HTML)를 띄우는 작은 로컬 서버.
demo_bundle_v1 폴더를 그대로 읽어 목록(manifest.json)을 만들고, 음원은 /bundle/ 경로로 내보냅니다.

    python demo/web/serve.py                       # 번들 위치 자동 탐색
    python demo/web/serve.py --bundle <폴더>        # 직접 지정
    python demo/web/serve.py --port 8765 --no-open

번들 찾는 순서: --bundle → 환경변수 HAI_DEMO_DIR → results/demo_bundle_v1 → outputs/stylematch/demo_bundle_v1
표준 라이브러리만 사용합니다 (추가 설치 없음).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent.parent
CANDIDATE_BUNDLES = (ROOT / "results" / "demo_bundle_v1", ROOT / "outputs" / "stylematch" / "demo_bundle_v1")
GROUPS = (("paired", "내 기타 원음 → 목표 톤"), ("separated", "실제 곡"), ("isolated", "페달 데모 녹음"))


def find_bundle(arg):
    options = [Path(arg)] if arg else []
    if os.environ.get("HAI_DEMO_DIR"):
        options.append(Path(os.environ["HAI_DEMO_DIR"]))
    options += CANDIDATE_BUNDLES
    for p in options:
        if (p / "separated").is_dir() or (p / "isolated").is_dir():
            return p.resolve()
    sys.exit("demo_bundle_v1 폴더를 찾지 못했습니다. 공유 드라이브의 results/demo_bundle_v1을 받아 "
             "--bundle <폴더> 로 지정하세요.")


def song_title(source_file, fallback):
    """'AC_DC - Back In Black (Official 4K Video) - acdcVEVO_guitar (mp3cut.net).wav' → 'AC/DC - Back In Black'."""
    name = Path(source_file or "").stem or fallback
    name = re.sub(r"\([^)]*\)|\[[^]]*\]", "", name)
    name = re.sub(r"_?guitar\b.*$", "", name, flags=re.I)
    parts = [p.strip(" -_") for p in name.split(" - ") if p.strip(" -_")]
    parts = [p for p in parts if not re.search(r"vevo$|official|lyric", p, re.I)]
    title = " - ".join(parts[:2]) if parts else fallback
    return title.replace("AC_DC", "AC/DC").replace("_", " ").strip()


def candidates_of(data):
    return [{k: c.get(k) for k in ("rank", "drive", "pedal", "knobs", "amp_crunch_db", "afx_distance")}
            for c in data.get("candidates", [])]


def dries_of(folder, kind, data):
    """원음 목록: 공통 Strat(샘플 폴더) + dry_<이름>/ 폴더들 (custom_dry.py가 만든 것)."""
    base = f"bundle/{kind}/{folder.name}/"
    out = []
    for sub in sorted(folder.glob("dry_*/result.json")):
        d = json.loads(sub.read_text(encoding="utf-8"))
        out.append({"name": sub.parent.name, "label": d.get("dry_label") or sub.parent.name[4:],
                    "mode": d.get("mode"), "base": f"{base}{sub.parent.name}/",
                    "files": sorted(p.name for p in sub.parent.glob("*.wav")), "candidates": candidates_of(d)})
    label = f"내 기타 원음 ({data['guitar']})" if data.get("guitar") else "공통 Strat 연주"
    out.append({"name": "", "label": label, "mode": "search", "base": base,
                "files": sorted(p.name for p in folder.glob("*.wav")), "candidates": candidates_of(data)})
    return out


def build_manifest(bundle):
    featured_file = WEB / "featured.json"
    featured = json.loads(featured_file.read_text(encoding="utf-8")) if featured_file.is_file() else {}
    groups = []
    for kind, label in GROUPS:
        items = []
        for n, rj in enumerate(sorted((bundle / kind).glob("*/result.json")), 1):
            d = json.loads(rj.read_text(encoding="utf-8"))
            folder = rj.parent
            files = sorted(p.name for p in folder.glob("*.wav"))
            items.append({
                "id": folder.name,
                "kind": kind,
                # 사용자용 화면: 페달 데모 녹음은 이름에 페달 · 노브(정답)가 드러나지 않게 번호로
                "title": (song_title(d.get("source_file"), folder.name) if kind == "separated"
                          else d.get("title", folder.name) if kind == "paired" else f"페달 데모 녹음 {n}"),
                "guitar": d.get("guitar"),
                "base": f"bundle/{kind}/{folder.name}/",
                "files": files,
                "candidates": candidates_of(d),
                "dries": dries_of(folder, kind, d),
            })
        if kind == "isolated":  # 녹음 속 클린 연주(같은 기타 · 같은 리프)를 원음으로 한 결과가 있는 것 → 맨 위 그룹
            matched = [it for it in items if any(d["name"] == "dry_clean" for d in it["dries"])]
            items = [it for it in items if it not in matched]
            for i, it in enumerate(matched, 1):
                it["title"] = f"클린 → 페달 녹음 {i}"
            if matched:
                groups.insert(0, {"kind": kind, "label": "내 클린 연주 → 페달 녹음", "items": matched})
        if items:
            groups.append({"kind": kind, "label": label, "items": items})
    return {"featured": featured.get("featured", []), "titles": featured.get("titles", {}), "groups": groups}


def run_custom(py, args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([py, str(WEB / "custom_dry.py"), *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", env=env)


def error_text(proc):
    err = (proc.stderr or proc.stdout).strip().splitlines()
    last = err[-1] if err else "알 수 없는 오류"
    if "VST" in last or "플러그인" in last or "passthrough" in last.lower():
        last = "VST 플러그인이 소리를 처리하지 않습니다 (MultiDrive PRO 체험판 · 라이선스 상태 확인 필요)."
    return last


def adjust(bundle, py, req):
    """노브 직접 조절 → 조정한 소리 wav 경로(번들 기준). 같은 요청은 캐시."""
    kind, sid, dry = req.get("kind"), req.get("id", ""), req.get("dry", "")
    sample = bundle / str(kind) / sid
    folder = sample / dry if dry else sample
    if kind not in ("paired", "separated", "isolated") or ".." in sid + dry or "/" in sid + dry or not (folder / "result.json").is_file():
        return False, "샘플을 찾지 못했습니다."
    spec = {k: req.get(k) for k in ("rank", "values", "crunch", "eq", "room_mix", "room_size")}
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    out = folder / "adjust" / f"{key}.wav"
    rel = out.relative_to(bundle).as_posix()
    if out.is_file():
        return True, rel
    out.parent.mkdir(exist_ok=True)
    job = out.with_suffix(".json")
    job.write_text(json.dumps({**spec, "dry_dir": str(folder), "sample_dir": str(sample), "out": str(out)}), encoding="utf-8")
    proc = run_custom(py, ["adjust", "--json", str(job)])
    job.unlink(missing_ok=True)
    return (True, rel) if proc.returncode == 0 else (False, error_text(proc))


def project_python(arg):
    """VST 렌더링이 되는 프로젝트 가상환경 python (없으면 지금 python)."""
    if arg:
        return arg
    for p in (ROOT / ".venv-cnn" / "Scripts" / "python.exe", ROOT / ".venv" / "Scripts" / "python.exe",
              ROOT / ".venv-cnn" / "bin" / "python", ROOT / ".venv" / "bin" / "python"):
        if p.is_file():
            return str(p)
    return sys.executable


def render_upload(bundle, py, sample, wav, search, label):
    """올린 원음으로 custom_dry.py render 실행 → (성공 여부, 메시지)."""
    kind, _, sid = sample.partition("/")
    folder = bundle / kind / sid
    if kind not in ("separated", "isolated") or not (folder / "result.json").is_file() or "/" in sid or ".." in sid:
        return False, "샘플을 찾지 못했습니다."
    name = time.strftime("up%m%d_%H%M%S")
    upload = folder / f"dry_{name}_input.wav"
    upload.write_bytes(wav)
    proc = run_custom(py, ["render", "--bundle", str(bundle), "--sample", sample, "--dry", str(upload), "--name", name,
                           "--label", label or "올린 원음"] + (["--search"] if search else []))
    upload.unlink(missing_ok=True)
    if proc.returncode == 0:
        return True, f"dry_{name}"
    shutil.rmtree(folder / f"dry_{name}", ignore_errors=True)  # 실패하면 반쯤 만든 폴더를 남기지 않음
    return False, error_text(proc)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, bundle=None, py=None, **kwargs):
        self.bundle = bundle
        self.py = py
        super().__init__(*args, directory=str(WEB), **kwargs)

    def send_json(self, ok, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200 if ok else 500)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/adjust":
            size = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(size) or b"{}") if 0 < size < 100_000 else {}
            ok, msg = adjust(self.bundle, self.py, req)
            self.send_json(ok, {"ok": ok, "url": f"bundle/{msg}" if ok else None, "error": None if ok else msg})
            return
        if url.path != "/api/render":
            self.send_error(404)
            return
        q = parse_qs(url.query)
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= 100 * 1024 * 1024:
            self.send_error(400, "wav 파일이 비었거나 100 MB를 넘습니다")
            return
        ok, msg = render_upload(self.bundle, self.py, q.get("sample", [""])[0], self.rfile.read(size),
                                q.get("search", ["0"])[0] == "1", q.get("label", [""])[0])
        body = json.dumps({"ok": ok, "dry": msg if ok else None, "error": None if ok else msg},
                          ensure_ascii=False).encode("utf-8")
        self.send_response(200 if ok else 500)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/manifest.json":  # 매번 새로 만들어 featured.json 수정이 새로고침만으로 반영되게
            body = json.dumps(build_manifest(self.bundle), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def translate_path(self, path):
        clean = unquote(urlparse(path).path)
        if clean.startswith("/bundle/"):
            target = (self.bundle / clean[len("/bundle/"):]).resolve()
            if self.bundle in target.parents and target.suffix == ".wav":  # 번들 밖·wav 외 파일은 내보내지 않음
                return str(target)
            return str(WEB / "__not_found__")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # 번들을 다시 만들면 새로고침만으로 새 소리가 나오게
        super().end_headers()

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main(argv=None):
    p = argparse.ArgumentParser(description="ToneMatch 페달 데모 페이지")
    p.add_argument("--bundle", help="demo_bundle_v1 폴더 (separated/, isolated/ 포함)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="브라우저 자동으로 열지 않기")
    p.add_argument("--py", help="원음 올리기 렌더링에 쓸 python (기본: .venv-cnn → .venv → 지금 python)")
    a = p.parse_args(argv)
    bundle = find_bundle(a.bundle)
    py = project_python(a.py)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, bundle=bundle, py=py))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"번들: {bundle}\n렌더링 python: {py}\n페이지: {url}  (종료: Ctrl+C)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
