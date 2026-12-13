#!/usr/bin/env python3
"""
Unified Interactive Data Collection Dashboard for ASL-Fusion.

Allows participants to complete static, dynamic J/Z, robustness-condition,
and continuous sequence collection sessions in one web interface with:
- Consent verification gate
- Collection progress & missing-class tracking
- Sample quality validation (sharpness, brightness, landmark & ROI checks)
- Session resume from existing metadata.jsonl
- Clean separation of raw full frames, clean ROI crops, 21-point landmarks,
  and dynamic trajectories (never draws overlays onto saved images).
"""

from __future__ import annotations

import base64
import json
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.adaptive_roi import extract_roi
from core.hand_detector import MediaPipeTaskHandDetector
from models.adaptive_fusion import compute_quality_indicators

STATIC_24_CLASSES = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]
DYNAMIC_CLASSES = ["J", "Z", "STATIC_I", "STATIC_D", "NON_TARGET_MOTION", "TRANSITION", "NO_HAND"]
SEQUENCE_PHRASES = ["BOOK", "HELLO", "LETTER", "SUCCESS", "ASSESSMENT", "THEQUICKBROWN"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

_detector: Optional[MediaPipeTaskHandDetector] = None
_active_sequences: Dict[str, dict] = {}


def get_detector() -> MediaPipeTaskHandDetector:
    global _detector
    if _detector is None:
        _detector = MediaPipeTaskHandDetector(
            model_path=ROOT / "hand_landmarker.task",
            max_hands=1,
            min_detection_confidence=0.5,
            min_presence_confidence=0.5,
        )
    return _detector


def _decode_b64_bgr(data_url: str) -> Optional[np.ndarray]:
    if not data_url:
        return None
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception:
        return None
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None


def compute_participant_progress(participant_id: str, data_root: Path = ROOT / "research_data") -> dict:
    static_counts = Counter()
    dynamic_counts = Counter()
    seq_phrases = Counter()

    static_meta = data_root / "static" / "metadata.jsonl"
    if static_meta.exists():
        with open(static_meta, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("participant_id") == participant_id:
                    static_counts[rec.get("gesture_label", "")] += 1

    dyn_meta = data_root / "dynamic" / "metadata.jsonl"
    if dyn_meta.exists():
        with open(dyn_meta, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("participant_id") == participant_id:
                    dynamic_counts[rec.get("gesture_label", "")] += 1

    seq_meta = data_root / "sequences" / "metadata.jsonl"
    if seq_meta.exists():
        with open(seq_meta, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("participant_id") == participant_id:
                    seq_phrases[rec.get("target_phrase", "")] += 1

    missing_static = [c for c in STATIC_24_CLASSES if static_counts[c] == 0]
    missing_dynamic = [c for c in DYNAMIC_CLASSES if dynamic_counts[c] == 0]
    missing_sequences = [p for p in SEQUENCE_PHRASES if seq_phrases[p] == 0]

    return {
        "participant_id": participant_id,
        "static_counts": dict(static_counts),
        "static_completed_classes": len(STATIC_24_CLASSES) - len(missing_static),
        "static_total_classes": len(STATIC_24_CLASSES),
        "missing_static_classes": missing_static,
        "dynamic_counts": dict(dynamic_counts),
        "missing_dynamic_classes": missing_dynamic,
        "sequence_counts": dict(seq_phrases),
        "missing_sequence_phrases": missing_sequences,
    }


DASHBOARD_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>ASL-Fusion Collection Dashboard</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0}
.card{background:#1e293b;border-radius:10px;padding:16px;margin-bottom:16px}
label{display:inline-block;margin:6px 12px 6px 0} select,input,button{padding:6px 10px;border-radius:6px;border:1px solid #475569;background:#0f172a;color:#f8fafc}
button{background:#2563eb;border:none;cursor:pointer;font-weight:600} button:hover{background:#1d4ed8}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
video{width:100%;border-radius:8px;background:#000} pre{background:#020617;padding:10px;border-radius:6px;overflow:auto;font-size:12px}
</style></head><body>
<h2>ASL-Fusion Unified Data Collection Dashboard</h2>
<div class="card">
  <label>Participant ID <input id="pid" value="P001"></label>
  <label>Session ID <input id="sid" value=""></label>
  <label>Mode <select id="mode"><option value="static">Static 24-Class</option><option value="dynamic">Dynamic J/Z & Distractors</option><option value="sequence">Continuous Sequence</option></select></label>
  <label>Label/Phrase <input id="label" value="A"></label><br>
  <label>Lighting <select id="light"><option>normal</option><option>low_light</option><option>backlit</option></select></label>
  <label>Background <select id="bg"><option>plain</option><option>indoor_clutter</option><option>visually_complex</option></select></label>
  <label>Orientation <select id="ori"><option>frontal</option><option>rotated</option></select></label>
  <label>Distance <select id="dist"><option>medium</option><option>near</option><option>far</option></select></label><br>
  <label><input type="checkbox" id="consent"> Signed Participant Consent Verified</label>
  <button onclick="loadProgress()">Resume / Check Progress</button>
</div>
<div class="grid">
  <div class="card">
    <video id="cam" autoplay playsinline></video><br><br>
    <button onclick="startCam()">Start Camera</button>
    <button onclick="captureStatic()">Save Static Sample</button>
    <button onclick="toggleSeq()">Start / Stop Trajectory</button>
  </div>
  <div class="card">
    <h4>Progress & Missing Classes</h4>
    <pre id="prog">Click "Resume / Check Progress" to load status.</pre>
    <h4>Last Capture Validation</h4>
    <pre id="log">Ready.</pre>
  </div>
</div>
<script>
let stream=null, seqId=null, seqTimer=null;
function ensureSid(){ if(!document.getElementById('sid').value) document.getElementById('sid').value='S_'+Date.now(); return document.getElementById('sid').value; }
async function startCam(){ stream=await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720}}); document.getElementById('cam').srcObject=stream; }
function grabFrame(){ const v=document.getElementById('cam'); const c=document.createElement('canvas'); c.width=v.videoWidth||640; c.height=v.videoHeight||480; c.getContext('2d').drawImage(v,0,0); return c.toDataURL('image/jpeg',0.95); }
async function loadProgress(){ const r=await fetch('/api/progress/'+document.getElementById('pid').value); document.getElementById('prog').textContent=JSON.stringify(await r.json(),null,2); }
async function captureStatic(){
  const body={participant_id:pid.value,session_id:ensureSid(),gesture_label:label.value,lighting:light.value,background:bg.value,orientation:ori.value,distance:dist.value,consent_verified:consent.checked,frame:grabFrame()};
  const r=await fetch('/api/collect/static',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  document.getElementById('log').textContent=JSON.stringify(await r.json(),null,2); loadProgress();
}
async function toggleSeq(){
  if(!seqId){
    seqId='SEQ_'+Date.now();
    seqTimer=setInterval(async()=>{
      await fetch('/api/collect/sequence_frame',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sequence_id:seqId,frame:grabFrame(),timestamp:performance.now()/1000})});
    },80);
    document.getElementById('log').textContent='Recording trajectory '+seqId+'...';
  } else {
    clearInterval(seqTimer);
    const r=await fetch('/api/collect/sequence_commit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sequence_id:seqId,participant_id:pid.value,session_id:ensureSid(),mode:mode.value,label:label.value,lighting:light.value,background:bg.value,consent_verified:consent.checked})});
    document.getElementById('log').textContent=JSON.stringify(await r.json(),null,2);
    seqId=null; loadProgress();
  }
}
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/progress/<participant_id>", methods=["GET"])
def api_progress(participant_id: str):
    return jsonify(compute_participant_progress(participant_id))


@app.route("/api/collect/static", methods=["POST"])
def api_collect_static():
    data = request.get_json(silent=True) or {}
    if not data.get("consent_verified"):
        return jsonify({"success": False, "error": "Consent verification is required."}), 400

    pid = str(data.get("participant_id", "")).strip()
    sid = str(data.get("session_id", "")).strip() or f"S_{int(time.time())}"
    label = str(data.get("gesture_label", "")).strip().upper()
    if not pid or not label:
        return jsonify({"success": False, "error": "participant_id and gesture_label required."}), 400

    frame = _decode_b64_bgr(data.get("frame", ""))
    if frame is None:
        return jsonify({"success": False, "error": "Invalid frame"}), 400

    clean_frame = cv2.flip(frame, 1)
    dets = get_detector().detect(clean_frame)
    det = dets[0] if dets else None
    roi_res = extract_roi(clean_frame, det.bbox, img_size=300, strategy="adaptive", landmarks_px=det.landmarks_px) if det else None

    q = compute_quality_indicators(
        roi_res.crop if (roi_res and roi_res.valid) else clean_frame,
        hand_visibility=roi_res.hand_visibility_ratio if roi_res else 0.0,
        landmark_available=1.0 if det else 0.0,
        landmark_stability=1.0,
        out_of_frame_ratio=roi_res.out_of_frame_ratio if roi_res else 1.0,
    )
    quality_ok = bool(det is not None and roi_res is not None and roi_res.valid and q[0] >= 0.03)

    out_root = ROOT / "research_data" / "static"
    raw_dir = out_root / "raw_frames" / pid / sid / label
    roi_dir = out_root / "roi_crops" / pid / sid / label
    lm_dir = out_root / "landmarks" / pid / sid / label
    for d in (raw_dir, roi_dir, lm_dir):
        d.mkdir(parents=True, exist_ok=True)

    ts = time.time()
    sample_id = f"{pid}_{sid}_{label}_{int(ts * 1000)}_{uuid.uuid4().hex[:4]}"
    raw_path = raw_dir / f"{sample_id}.jpg"
    cv2.imwrite(str(raw_path), clean_frame)

    roi_path = None
    if roi_res and roi_res.valid and roi_res.crop is not None:
        roi_path = roi_dir / f"{sample_id}.jpg"
        cv2.imwrite(str(roi_path), roi_res.crop)

    lm_path = None
    if det is not None:
        lm_path = lm_dir / f"{sample_id}.npz"
        np.savez_compressed(lm_path, landmarks_norm=det.landmarks_norm, landmarks_px=det.landmarks_px, bbox=np.array(det.bbox, dtype=np.int32))

    rec = {
        "sample_id": sample_id,
        "participant_id": pid,
        "session_id": sid,
        "trial_id": int(ts * 1000),
        "device_id": str(data.get("device_id", "browser_webcam")),
        "resolution": f"{clean_frame.shape[1]}x{clean_frame.shape[0]}",
        "timestamp_sec": ts,
        "lighting": data.get("lighting", "normal"),
        "background": data.get("background", "plain"),
        "handedness": det.handedness if det else "Unknown",
        "orientation": data.get("orientation", "frontal"),
        "distance": data.get("distance", "medium"),
        "gesture_label": label,
        "recording_mode": "static",
        "consent_status": "VERIFIED_CONSENT",
        "landmark_detected": det is not None,
        "quality_ok": quality_ok,
        "raw_frame_path": str(raw_path.relative_to(ROOT)),
        "roi_crop_path": str(roi_path.relative_to(ROOT)) if roi_path else None,
        "landmark_path": str(lm_path.relative_to(ROOT)) if lm_path else None,
    }
    with open(out_root / "metadata.jsonl", "a", encoding="utf-8") as mf:
        mf.write(json.dumps(rec) + "\n")

    return jsonify({"success": True, "sample_id": sample_id, "landmark_detected": det is not None, "quality_ok": quality_ok})


@app.route("/api/collect/sequence_frame", methods=["POST"])
def api_sequence_frame():
    data = request.get_json(silent=True) or {}
    seq_id = str(data.get("sequence_id", "")).strip()
    frame = _decode_b64_bgr(data.get("frame", ""))
    if not seq_id or frame is None:
        return jsonify({"success": False}), 400
    clean = cv2.flip(frame, 1)
    dets = get_detector().detect(clean)
    lm = dets[0].landmarks_norm if dets else np.full((21, 3), np.nan, dtype=np.float32)
    buf = _active_sequences.setdefault(seq_id, {"landmarks": [], "timestamps": []})
    buf["landmarks"].append(lm)
    buf["timestamps"].append(float(data.get("timestamp", time.monotonic())))
    return jsonify({"success": True, "frames": len(buf["landmarks"])})


@app.route("/api/collect/sequence_commit", methods=["POST"])
def api_sequence_commit():
    data = request.get_json(silent=True) or {}
    if not data.get("consent_verified"):
        return jsonify({"success": False, "error": "Consent verification required."}), 400
    seq_id = str(data.get("sequence_id", "")).strip()
    buf = _active_sequences.pop(seq_id, None)
    if not buf or not buf["landmarks"]:
        return jsonify({"success": False, "error": "No frames buffered"}), 400

    pid = str(data.get("participant_id", "P001")).strip()
    sid = str(data.get("session_id", "S_0")).strip()
    mode = data.get("mode", "dynamic")
    label = str(data.get("label", "J")).strip().upper()
    subdir = "dynamic" if mode == "dynamic" else "sequences"
    out_root = ROOT / "research_data" / subdir
    seq_dir = out_root / "sequences" / pid / sid / label
    seq_dir.mkdir(parents=True, exist_ok=True)
    npz_path = seq_dir / f"{seq_id}.npz"
    np.savez_compressed(npz_path, landmarks_norm=np.stack(buf["landmarks"], axis=0), timestamps_sec=np.array(buf["timestamps"], dtype=np.float64))

    rec = {
        "sequence_id": seq_id,
        "participant_id": pid,
        "session_id": sid,
        "gesture_label": label if mode == "dynamic" else None,
        "target_phrase": label if mode != "dynamic" else None,
        "lighting": data.get("lighting", "normal"),
        "background": data.get("background", "plain"),
        "num_frames": len(buf["landmarks"]),
        "consent_status": "VERIFIED_CONSENT",
        "sequence_path": str(npz_path.relative_to(ROOT)),
    }
    with open(out_root / "metadata.jsonl", "a", encoding="utf-8") as mf:
        mf.write(json.dumps(rec) + "\n")
    return jsonify({"success": True, "sequence_id": seq_id, "num_frames": len(buf["landmarks"])})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)

