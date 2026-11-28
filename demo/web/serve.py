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
import json
import os
import re
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent.parent
CANDIDATE_BUNDLES = (ROOT / "results" / "demo_bundle_v1", ROOT / "outputs" / "stylematch" / "demo_bundle_v1")
GROUPS = (("separated", "실제 곡"), ("isolated", "실물 페달 녹음"))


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


def recording_title(data):
    label = data.get("reference_pedal_label") or data.get("id")
    knobs = (data.get("knobs_clock") or "").replace("=", " ")
    return f"{label} · {knobs}" if knobs else label


def build_manifest(bundle):
    featured_file = WEB / "featured.json"
    featured = json.loads(featured_file.read_text(encoding="utf-8")) if featured_file.is_file() else {}
    groups = []
    for kind, label in GROUPS:
        items = []
        for rj in sorted((bundle / kind).glob("*/result.json")):
            d = json.loads(rj.read_text(encoding="utf-8"))
            folder = rj.parent
            files = sorted(p.name for p in folder.glob("*.wav"))
            items.append({
                "id": folder.name,
                "kind": kind,
                "title": song_title(d.get("source_file"), folder.name) if kind == "separated" else recording_title(d),
                "base": f"bundle/{kind}/{folder.name}/",
                "files": files,
                "truth_drive": d.get("truth_drive"),
                "reference_pedal": d.get("reference_pedal_label"),
                "knobs_clock": d.get("knobs_clock"),
                "candidates": [{k: c.get(k) for k in ("rank", "drive", "pedal", "knobs", "amp_crunch_db", "afx_distance")}
                               for c in d.get("candidates", [])],
            })
        if items:
            groups.append({"kind": kind, "label": label, "items": items})
    return {"featured": featured.get("featured", []), "titles": featured.get("titles", {}), "groups": groups}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, bundle=None, **kwargs):
        self.bundle = bundle
        super().__init__(*args, directory=str(WEB), **kwargs)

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

    def log_message(self, fmt, *args):
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main(argv=None):
    p = argparse.ArgumentParser(description="ToneMatch 페달 데모 페이지")
    p.add_argument("--bundle", help="demo_bundle_v1 폴더 (separated/, isolated/ 포함)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="브라우저 자동으로 열지 않기")
    a = p.parse_args(argv)
    bundle = find_bundle(a.bundle)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, bundle=bundle))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"번들: {bundle}\n페이지: {url}  (종료: Ctrl+C)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
