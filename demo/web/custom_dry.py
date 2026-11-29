"""
demo/web/custom_dry.py

데모 번들(demo_bundle_v1)을 다시 만드는 도구. VST · pedalboard가 필요하므로 프로젝트 가상환경 python으로 실행합니다.

  targets  목표 소리를 곡 · 녹음의 "앞부분"에서 다시 자름 (기존 목표는 target_mid.wav로 보관)
           → 공통 Strat 결과의 음량 · +EQ · 리버브 · 기본 노브 대조를 새 목표에 맞춰 다시 만듦
  clean    실물 페달 녹음 앞부분의 클린 연주(같은 기타 · 같은 연주자)를 원음으로 다시 탐색 → dry_clean/
  render   원음 wav 하나로 샘플 하나를 다시 만듦 → dry_<이름>/
           기본: 이미 찾은 설정을 그 원음에 걸고 음량만 맞춤 (약 10초)
           --search: 그 원음으로 처음부터 다시 탐색 (약 1–2분)

    .venv-cnn\\Scripts\\python.exe demo/web/custom_dry.py targets --bundle outputs/stylematch/demo_bundle_v1
    .venv-cnn\\Scripts\\python.exe demo/web/custom_dry.py clean   --bundle outputs/stylematch/demo_bundle_v1
    .venv-cnn\\Scripts\\python.exe demo/web/custom_dry.py render  --bundle ... --sample separated/nirvana_breed --dry my.wav --name mine --search

결과 폴더 구조 (샘플 폴더 아래):
    target.wav                      목표 (모든 원음이 공유)
    dry.wav, top1.wav, ...          공통 Strat 원음 결과
    dry_<이름>/dry.wav, top1.wav …  다른 원음 결과 + result.json (dry_label, mode)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from effects import load_effects, render_chain  # noqa: E402
from effects.audio_io import read_mono  # noqa: E402
from stylematch.afx import afx_distance, embed, embed_long  # noqa: E402
from stylematch.match import (DEFAULT_AMP, _rms_db, apply_room, match_effects, match_tone,  # noqa: E402
                              match_volume, render_match)
from stylematch.run_targets import describe  # noqa: E402
from stylematch.spectrum_eq import apply_spectrum_eq  # noqa: E402
from scripts.prepare_step3_targets import normalize  # noqa: E402  목표 음량 기준 (TARGET_RMS_DB)

SR = 44100
LOCAL = ROOT / "data" / "local"
SOURCES = {"separated": LOCAL / "step3_real_data", "isolated": LOCAL / "step3_val_v3_fx"}
CLEAN = LOCAL / "step3_val_v3_clean"
CSVS = {"separated": LOCAL / "step3_targets_intro_v1" / "targets.csv",
        "isolated": LOCAL / "step3_targets_val_v3fx" / "targets.csv"}
ROOMS = {"_room1": (0.20, 0.50), "_room2": (0.35, 0.75)}
_effects = None


def effects():
    global _effects
    if _effects is None:
        _effects = load_effects()
    return _effects


def rows(kind):
    return {r["id"]: r for r in csv.DictReader(open(CSVS[kind], encoding="utf-8-sig"))}


def write(path, x):
    sf.write(path, np.asarray(x, np.float32), SR, subtype="FLOAT")


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, np.float64))))) + 1e-12


def playing_start(x, rel_db=-30.0, hop=0.05):
    """소리가 실제로 시작하는 지점 (앞쪽 무음 건너뛰기)."""
    n = int(hop * SR)
    frames = [rms(x[i:i + n]) for i in range(0, max(1, len(x) - n), n)]
    peak = max(frames)
    first = next(i for i, v in enumerate(frames) if v >= peak * 10 ** (rel_db / 20))
    return max(0, first * n - n)


def load_dry(path, seconds):
    x, _ = read_mono(path, SR)
    s = playing_start(x)
    x = x[s:s + int(seconds * SR)]
    return (x * (10 ** (-12 / 20) / max(float(np.max(np.abs(x))), 1e-9))).astype(np.float32)  # 공통 dry와 같은 −12 dBFS 피크


def source_full(kind, row):
    return read_mono(SOURCES[kind] / row["source_file"], SR)[0]


def front_clip(kind, row, seconds):
    """곡: 기타가 처음 들어오는 지점(intro start_sec)부터 / 녹음: 이펙트 부분 맨 앞부터."""
    x = source_full(kind, row)
    s = int(float(row["start_sec"]) * SR) if kind == "separated" else playing_start(x)
    return normalize(x[s:s + int(seconds * SR)])


def finalize(folder, dry, target, chains, te, extra=None):
    """체인들을 dry에 걸어 음량 맞춤 → top · +EQ · 리버브 · 기본 노브 대조 · result.json 저장."""
    folder.mkdir(parents=True, exist_ok=True)
    eff, effs = match_effects(), effects()
    target_db = _rms_db(target)
    write(folder / "dry.wav", dry)
    cands = []
    for rank, chain in enumerate(chains, 1):
        chain, _ = match_volume(dry, chain, target_db, SR, eff)
        wet = np.asarray(render_match(dry, SR, chain, eff), np.float32)
        eq, _ = apply_spectrum_eq(wet, target, SR)
        write(folder / f"top{rank}.wav", wet)
        write(folder / f"top{rank}_eq.wav", eq)
        for suffix, (mix, size) in ROOMS.items():
            write(folder / f"top{rank}{suffix}.wav", apply_room(wet, SR, mix, size))
            write(folder / f"top{rank}_eq{suffix}.wav", apply_room(eq, SR, mix, size))
        cands.append({"rank": rank, **describe(chain, effs), "afx_distance": round(afx_distance(embed(wet, SR), te), 4),
                      "chain": chain})
    top = cands[0]["drive"]
    base_chain = {"amp_id": DEFAULT_AMP, "chain": [
        {"effect_type": top, "values": {q["name"]: q["default"] for q in effs[top]["params"]}}]}
    base = np.asarray(render_chain(dry, SR, base_chain), np.float32)
    write(folder / "baseline_default.wav", base * (rms(target) / rms(base)))
    result = {**(extra or {}), "candidates": cands}
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def sample_dirs(bundle, only=None):
    for kind in ("separated", "isolated"):
        meta = rows(kind)
        for rj in sorted((bundle / kind).glob("*/result.json")):
            sid = rj.parent.name
            if only and f"{kind}/{sid}" not in only and sid not in only:
                continue
            yield kind, sid, rj.parent, meta.get(sid)


def cmd_targets(a):
    """목표를 앞부분으로 → 공통 Strat 결과(이미 렌더된 소리)를 새 목표 음량에 맞추고 +EQ · 리버브를 다시 만듦.
    VST를 다시 돌리지 않음: 음량 맞춤은 결과 전체에 같은 배율을 곱하는 것과 같으므로 설정 · 톤은 그대로."""
    bundle = Path(a.bundle)
    for kind, sid, folder, row in sample_dirs(bundle, a.only):
        if row is None:
            print(f"건너뜀 (원본 정보 없음): {sid}")
            continue
        if not (folder / "target_mid.wav").is_file():
            (folder / "target.wav").replace(folder / "target_mid.wav")
        target = front_clip(kind, row, a.seconds)
        write(folder / "target.wav", target)
        gain_db = []
        for rank in (1, 2, 3):
            path = folder / f"top{rank}.wav"
            if not path.is_file():
                continue
            wet, _ = sf.read(path, dtype="float32")
            g = rms(target) / rms(wet)
            wet = wet * g
            gain_db.append(round(float(20 * np.log10(g)), 1))
            eq, _ = apply_spectrum_eq(wet, target, SR)
            write(path, wet)
            write(folder / f"top{rank}_eq.wav", eq)
            for suffix, (mix, size) in ROOMS.items():
                write(folder / f"top{rank}{suffix}.wav", apply_room(wet, SR, mix, size))
                write(folder / f"top{rank}_eq{suffix}.wav", apply_room(eq, SR, mix, size))
        base, _ = sf.read(folder / "baseline_default.wav", dtype="float32")
        write(folder / "baseline_default.wav", base * (rms(target) / rms(base)))
        res = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        res["target_clip"] = {"from": "front", "start_sec": None if kind == "isolated" else float(row["start_sec"]),
                              "seconds": round(len(target) / SR, 2), "result_gain_db": gain_db}
        (folder / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{kind[:3]} {sid[:40]:40s} 목표 {len(target) / SR:.1f}s, 결과 음량 {gain_db} dB", flush=True)


def search_with(dry, target, te, budget):
    res = match_tone(dry, target, SR, k=3, budget=budget, target_embedding=te, volume=False)
    return [c["chain"] for c in res["candidates"]]


def cmd_clean(a):
    """실물 녹음의 클린 부분을 원음으로 다시 탐색."""
    bundle = Path(a.bundle)
    for kind, sid, folder, row in sample_dirs(bundle, a.only):
        if kind != "isolated" or row is None or not (CLEAN / row["source_file"]).is_file():
            continue
        t0 = time.perf_counter()
        dry = load_dry(CLEAN / row["source_file"], a.seconds)
        target, _ = sf.read(folder / "target.wav", dtype="float32")
        te = embed_long(source_full(kind, row), SR)
        chains = search_with(dry, target, te, a.budget)
        res = finalize(folder / "dry_clean", dry, target, chains, te,
                       {"dry_label": "이 녹음의 클린 연주", "mode": "search"})
        print(f"{sid[:40]:40s} → {[c['drive'] for c in res['candidates']]} ({time.perf_counter() - t0:.0f}s)", flush=True)


def cmd_render(a):
    bundle = Path(a.bundle)
    kind, sid = a.sample.split("/", 1)
    folder = bundle / kind / sid
    row = rows(kind).get(sid)
    dry = load_dry(a.dry, a.seconds)
    target, _ = sf.read(folder / "target.wav", dtype="float32")
    te = embed_long(source_full(kind, row), SR) if row else embed_long(target, SR)
    if a.search:
        chains = search_with(dry, target, te, a.budget)
    else:
        chains = [c["chain"] for c in json.loads((folder / "result.json").read_text(encoding="utf-8"))["candidates"]]
    out = folder / f"dry_{a.name}"
    res = finalize(out, dry, target, chains, te, {"dry_label": a.label or a.name, "mode": "search" if a.search else "apply"})
    print(json.dumps({"ok": True, "folder": str(out), "drives": [c["drive"] for c in res["candidates"]]}, ensure_ascii=False))


GUITARS = {"strat_chords": "Strat 코드", "ibanez_chords": "Ibanez 코드", "ibanez_neck_hu": "Ibanez 넥 험버커",
           "ibanez_bridge_hu": "Ibanez 브리지 험버커", "ibanez_bridge_neck_sc": "Ibanez 싱글코일"}


def cmd_paired(a):
    """같은 연주 짝 데이터 가져오기 (Step 2 탐색 결과): 기타 원음(dry) · 목표 · 그 원음으로 찾은 결과가 이미 렌더돼 있음.
    → bundle/paired/<번호>/ (VST 불필요). --src = 공유 드라이브 results/step2_real_v1, --list = 청취 세트 정답표 csv."""
    bundle, src = Path(a.bundle), Path(a.src)
    rows_ = list(csv.DictReader(open(a.list, encoding="utf-8-sig")))
    effs = effects()
    for n, r in enumerate(rows_, 1):
        sid = r["샘플"]
        hits = list((src / "search" / "shards").glob(f"*/samples/{sid}"))
        if not hits:
            print(f"없음: {sid}")
            continue
        s = hits[0]
        res = json.loads((s / "result.json").read_text(encoding="utf-8"))
        out = bundle / "paired" / f"pair_{n:02d}"
        out.mkdir(parents=True, exist_ok=True)
        dry, _ = read_mono(s / "dry.wav", SR)
        target, _ = read_mono(s / "target.wav", SR)
        wet, _ = read_mono(s / "cma_best.wav", SR)
        write(out / "dry.wav", dry)
        write(out / "target.wav", target)
        write(out / "top1.wav", wet)
        for suffix, (mix, size) in ROOMS.items():
            write(out / f"top1{suffix}.wav", apply_room(wet, SR, mix, size))
        chain = res["ranked"][0]["chain"]
        guitar = GUITARS.get(r.get("기타", ""), r.get("기타", ""))
        (out / "result.json").write_text(json.dumps({
            "id": out.name, "kind": "paired", "source_sample": sid, "guitar": guitar,
            "title": f"{guitar} 연주 · 목표 톤 {n}",
            "candidates": [{"rank": 1, **describe(chain, effs), "afx_distance": None, "chain": chain}],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{out.name} ← {sid}", flush=True)


def front_strat(seconds):
    """공통 Strat 연주(IDMT FS_Lick1)를 연주가 시작되는 '처음'부터 자름 (기존 common_dry는 가장 큰 구간, 2.0초부터)."""
    import io
    import zipfile
    from stylematch.evaluate import DRY_NAME, IDMT_ZIP
    with zipfile.ZipFile(IDMT_ZIP) as z:
        x, sr = sf.read(io.BytesIO(z.read(DRY_NAME)), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    s = playing_start(x)
    d = x[s:s + int(seconds * SR)]
    return (d * (10 ** (-12 / 20) / np.max(np.abs(d)))).astype(np.float32)


def cmd_frontdry(a):
    """공통 Strat 원음을 처음부터 자른 파일만 만듦 (VST 불필요) → --out"""
    write(Path(a.out), front_strat(a.seconds))
    print(f"→ {a.out}")


def cmd_restrat(a):
    """기타 원음(공통 Strat)을 연주 처음부터로 바꾸고, 이미 찾은 설정으로 결과를 다시 렌더 (VST 필요).
    --dry: frontdry로 만든 wav (없으면 IDMT 원본에서 직접 자름)"""
    bundle = Path(a.bundle)
    dry = load_dry(a.dry, a.seconds) if a.dry else front_strat(a.seconds)
    for kind in ("separated", "isolated"):
        for rj in sorted((bundle / kind).glob("*/result.json")):
            if a.only and rj.parent.name not in a.only:
                continue
            t0 = time.perf_counter()
            folder = rj.parent
            old = json.loads(rj.read_text(encoding="utf-8"))
            target, _ = sf.read(folder / "target.wav", dtype="float32")
            te = embed_long(target, SR)
            extra = {k: v for k, v in old.items() if k != "candidates"}
            extra["dry_clip"] = {"from": "front", "seconds": round(len(dry) / SR, 2)}
            finalize(folder, dry, target, [c["chain"] for c in old["candidates"]], te, extra)
            print(f"{kind[:3]} {folder.name[:40]:40s} ({time.perf_counter() - t0:.0f}s)", flush=True)


def cmd_cleanclip(a):
    """실물 녹음 앞부분의 클린 연주를 clean.wav로 저장 (듣기용 '실물 원음', VST 불필요). 목표와 같은 음량 기준."""
    bundle = Path(a.bundle)
    for kind, sid, folder, row in sample_dirs(bundle, a.only):
        if kind == "isolated" and row and (CLEAN / row["source_file"]).is_file():
            x, _ = read_mono(CLEAN / row["source_file"], SR)
            s = playing_start(x)
            write(folder / "clean.wav", normalize(x[s:s + int(a.seconds * SR)]))
            print(f"{sid[:40]:40s} clean.wav {min(len(x) - s, int(a.seconds * SR)) / SR:.1f}s", flush=True)


def cmd_adjust(a):
    """노브 직접 조절: 요청 JSON → wav 한 개.
    드라이브 노브 · 크런치가 원래와 같으면 이미 렌더된 소리를 쓰고(VST 불필요), 다르면 VST로 다시 렌더.
    리버브(mix · size)는 항상 맨 마지막 단계로 적용."""
    req = json.loads(Path(a.json).read_text(encoding="utf-8"))
    folder, sample = Path(req["dry_dir"]), Path(req["sample_dir"])
    rank = int(req["rank"])
    chain = json.loads((folder / "result.json").read_text(encoding="utf-8"))["candidates"][rank - 1]["chain"]
    drive = next(i for i in chain["chain"] if i["effect_type"] != "amp_crunch")
    crunch = next((i for i in chain["chain"] if i["effect_type"] == "amp_crunch"), None)
    new_vals = {k: float(req["values"].get(k, v)) for k, v in drive["values"].items()}
    new_crunch = float(req.get("crunch", crunch["values"]["drive_db"] if crunch else 0.0))
    same = (all(abs(new_vals[k] - float(v)) < 0.051 for k, v in drive["values"].items())
            and abs(new_crunch - (crunch["values"]["drive_db"] if crunch else 0.0)) < 0.051)
    if same:
        wet, _ = sf.read(folder / f"top{rank}.wav", dtype="float32")
    else:
        dry, _ = sf.read(folder / "dry.wav", dtype="float32")
        drive["values"] = new_vals
        items = [drive, {"effect_type": "amp_crunch", "values": {"drive_db": new_crunch}}]
        wet = np.asarray(render_match(dry, SR, {**chain, "chain": items}, match_effects()), np.float32)
    if req.get("eq"):
        target, _ = sf.read(sample / "target.wav", dtype="float32")
        wet, _ = apply_spectrum_eq(wet, target, SR)
    mix, size = float(req.get("room_mix", 0)), float(req.get("room_size", 0.6))
    if mix > 0:
        wet = apply_room(wet, SR, mix, size)
    write(Path(req["out"]), wet)
    print(json.dumps({"ok": True, "rendered": not same}))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("adjust").add_argument("--json", required=True, help="serve.py가 만든 요청 JSON")
    fd = sub.add_parser("frontdry")
    fd.add_argument("--out", required=True)
    fd.add_argument("--seconds", type=float, default=5.5)
    rs = sub.add_parser("restrat")
    rs.add_argument("--bundle", required=True)
    rs.add_argument("--dry", help="frontdry로 만든 wav")
    rs.add_argument("--seconds", type=float, default=5.5)
    rs.add_argument("--only", nargs="+")
    pp = sub.add_parser("paired")
    pp.add_argument("--bundle", required=True)
    pp.add_argument("--src", required=True, help="results/step2_real_v1 폴더 (search/shards/*/samples/ 포함)")
    pp.add_argument("--list", required=True, help="샘플 목록 csv ('샘플', '기타' 열; outputs/step2_listening/정답표_청취후에_열기.csv)")
    for name in ("targets", "clean", "render", "cleanclip"):
        s = sub.add_parser(name)
        s.add_argument("--bundle", required=True)
        s.add_argument("--seconds", type=float, default=10.0, help="목표 · 원음 길이 (초)")
        s.add_argument("--budget", type=int, default=30, help="다시 탐색할 때 페달당 렌더 횟수")
        s.add_argument("--only", nargs="+", help="이 샘플만 (폴더 이름 또는 kind/이름)")
    r = sub.choices["render"]
    r.add_argument("--sample", required=True, help="kind/폴더이름 (예: separated/nirvana_breed)")
    r.add_argument("--dry", required=True, help="원음 wav (클린 기타)")
    r.add_argument("--name", default="mine", help="결과 폴더 이름 dry_<name>")
    r.add_argument("--label", help="화면에 보일 원음 이름")
    r.add_argument("--search", action="store_true", help="이 원음으로 처음부터 다시 탐색")
    a = p.parse_args(argv)
    {"targets": cmd_targets, "clean": cmd_clean, "render": cmd_render, "cleanclip": cmd_cleanclip,
     "adjust": cmd_adjust, "paired": cmd_paired, "frontdry": cmd_frontdry, "restrat": cmd_restrat}[a.cmd](a)


if __name__ == "__main__":
    main()
