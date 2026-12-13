#!/usr/bin/env python3
"""
ASL-Fusion Unified Browser-Based Research Data Collection Dashboard.

Supports four collection modes:
1. Static alphabet collection (24 static letters; J & Z excluded)
2. Dynamic J/Z & distractor collection (countdown + review + accept/reject)
3. Environmental robustness collection (balanced lighting/background/pose schedule)
4. Fingerspelling sequence collection

Maintains strict separation between clean saved frames/ROIs and browser canvas overlays.
Records all rejected samples and reasons (never silently discards).
"""

from __future__ import annotations

import base64
import json
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml
from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.adaptive_roi import extract_roi
from core.hand_detector import MediaPipeTaskHandDetector
from models.adaptive_fusion import compute_quality_indicators

STATIC_24_CLASSES = [c for c in "ABCDEFGHIKLMNOPQRSTUVWXY"]
DYNAMIC_CLASSES = ["J", "Z", "STATIC_I", "STATIC_D", "NON_TARGET_MOTION", "TRANSITION"]
SEQUENCE_PHRASES = ["BOOK", "HELLO", "LETTER", "SUCCESS", "ASSESSMENT", "THEQUICKBROWN"]

PROFILES_PATH = ROOT / "configs" / "collection_profiles.yaml"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

_detector: Optional[MediaPipeTaskHandDetector] = None
_active_sequences: Dict[str, dict] = {}
_last_capture_time_by_session: Dict[str, float] = {}


def load_profiles() -> dict:
    if PROFILES_PATH.exists():
        return yaml.safe_load(PROFILES_PATH.read_text(encoding="utf-8"))["profiles"]
    return {
        "pilot": {
            "name": "Pilot Profile",
            "target_participants": 2,
            "sessions_per_participant": 2,
            "static_classes": 24,
            "static_samples_per_letter_per_session": 10,
            "dynamic_j_per_participant": 10,
            "dynamic_z_per_participant": 10,
            "sequence_trials_per_participant": 5,
        }
    }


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


def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _record_rejection(data_root: Path, payload: dict) -> None:
    rej_path = data_root / "rejected_samples.jsonl"
    rej_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rej_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


def compute_participant_progress(
    participant_id: str,
    profile_name: str = "pilot",
    data_root: Path = ROOT / "research_data",
) -> dict:
    profiles = load_profiles()
    prof = profiles.get(profile_name, profiles["pilot"])

    static_rows = [r for r in _read_jsonl(data_root / "static" / "metadata.jsonl") if r.get("participant_id") == participant_id]
    dyn_rows = [r for r in _read_jsonl(data_root / "dynamic" / "metadata.jsonl") if r.get("participant_id") == participant_id]
    seq_rows = [r for r in _read_jsonl(data_root / "sequences" / "metadata.jsonl") if r.get("participant_id") == participant_id]

    static_counts = Counter(r.get("gesture_label", "") for r in static_rows)
    dyn_counts = Counter(r.get("gesture_label", "") for r in dyn_rows)
    seq_counts = Counter(r.get("target_phrase", "") for r in seq_rows)
    sessions = sorted({r.get("session_id", "") for r in static_rows + dyn_rows + seq_rows if r.get("session_id")})

    target_static_per_letter = prof["sessions_per_participant"] * prof["static_samples_per_letter_per_session"]
    missing_static = [c for c in STATIC_24_CLASSES if static_counts[c] < target_static_per_letter]

    return {
        "participant_id": participant_id,
        "profile": profile_name,
        "profile_targets": prof,
        "sessions_recorded": sessions,
        "static_counts": dict(static_counts),
        "static_total_accepted": len(static_rows),
        "static_completed_classes": sum(1 for c in STATIC_24_CLASSES if static_counts[c] >= target_static_per_letter),
        "static_started_classes": sum(1 for c in STATIC_24_CLASSES if static_counts[c] > 0),
        "missing_static_classes": missing_static,
        "dynamic_counts": dict(dyn_counts),
        "j_remaining": max(0, prof["dynamic_j_per_participant"] - dyn_counts["J"]),
        "z_remaining": max(0, prof["dynamic_z_per_participant"] - dyn_counts["Z"]),
        "sequence_counts": dict(seq_counts),
        "sequences_remaining": max(0, prof["sequence_trials_per_participant"] - len(seq_rows)),
    }


def compute_global_quality_report(profile_name: str = "pilot", data_root: Path = ROOT / "research_data") -> dict:
    profiles = load_profiles()
    prof = profiles.get(profile_name, profiles["pilot"])
    static_rows = _read_jsonl(data_root / "static" / "metadata.jsonl")
    dyn_rows = _read_jsonl(data_root / "dynamic" / "metadata.jsonl")
    seq_rows = _read_jsonl(data_root / "sequences" / "metadata.jsonl")
    rej_rows = _read_jsonl(data_root / "rejected_samples.jsonl")

    all_accepted = static_rows + dyn_rows + seq_rows
    participants = sorted({r.get("participant_id", "") for r in all_accepted if r.get("participant_id")})
    per_class = Counter(r.get("gesture_label", "") for r in static_rows)
    per_participant = Counter(r.get("participant_id", "") for r in all_accepted)
    rej_reasons = Counter(r.get("rejection_reason", "unknown") for r in rej_rows)

    return {
        "profile": profile_name,
        "target_participants": prof["target_participants"],
        "registered_participants": len(participants),
        "participants": participants,
        "total_accepted_static": len(static_rows),
        "total_accepted_dynamic": len(dyn_rows),
        "total_accepted_sequences": len(seq_rows),
        "total_accepted": len(all_accepted),
        "total_rejected": len(rej_rows),
        "rejection_reasons": dict(rej_reasons),
        "per_class_static_distribution": {c: per_class[c] for c in STATIC_24_CLASSES},
        "per_participant_distribution": dict(per_participant),
        "remaining_participants": max(0, prof["target_participants"] - len(participants)),
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ASL-Fusion Research Data Collection Dashboard</title>
<style>
:root{--bg:#0b1120;--card:#111c33;--border:#243454;--text:#e2e8f0;--accent:#3b82f6;--ok:#10b981;--warn:#f59e0b;--err:#ef4444}
*{box-sizing:border-box} body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text)}
.wrap{max-width:1280px;margin:0 auto;padding:18px}
.header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px}
.tabs{display:flex;gap:8px;flex-wrap:wrap}
.tab{padding:8px 14px;border-radius:8px;background:var(--card);border:1px solid var(--border);color:var(--text);cursor:pointer;font-weight:600}
.tab.active{background:var(--accent);border-color:var(--accent)}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:16px} @media(max-width:920px){.grid{grid-template-columns:1fr}}
.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:10px}
label{font-size:13px;color:#94a3b8;display:flex;flex-direction:column;gap:4px}
input,select{padding:7px 10px;border-radius:7px;border:1px solid var(--border);background:#090f1d;color:var(--text)}
button{padding:8px 14px;border-radius:8px;border:none;background:var(--accent);color:#fff;font-weight:600;cursor:pointer}
button.ok{background:var(--ok)} button.warn{background:var(--warn);color:#000} button.err{background:var(--err)} button:disabled{opacity:.45;cursor:not-allowed}
.stage{position:relative;width:100%;background:#000;border-radius:10px;overflow:hidden;aspect-ratio:16/9}
video,canvas.overlay{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
.badge{padding:5px 10px;border-radius:999px;font-size:12px;font-weight:600;background:#1e293b}
.badge.ok{background:#064e3b;color:#6ee7b7} .badge.err{background:#7f1d1d;color:#fca5a5} .badge.warn{background:#78350f;color:#fde68a}
pre{background:#060b16;padding:10px;border-radius:8px;overflow:auto;font-size:12px;max-height:240px}
.countdown{position:absolute;inset:0;display:none;align-items:center;justify-content:center;font-size:72px;font-weight:800;background:rgba(0,0,0,.45);color:#fff}
</style></head><body>
<div class="wrap">
  <div class="header">
    <div><h2 style="margin:0">ASL-Fusion Research Data Collector</h2><small style="color:#94a3b8">Clean frames & landmarks saved separately · Preview overlays never saved</small></div>
    <div class="tabs">
      <button class="tab active" onclick="setMode('static',this)">1. Static (24)</button>
      <button class="tab" onclick="setMode('dynamic',this)">2. Dynamic J/Z</button>
      <button class="tab" onclick="setMode('robustness',this)">3. Robustness</button>
      <button class="tab" onclick="setMode('sequence',this)">4. Sequences</button>
      <button class="tab" onclick="showQuality(this)">5. Quality Report</button>
    </div>
  </div>

  <div class="card">
    <div class="row">
      <label>Profile <select id="profile" onchange="loadProgress()"><option value="pilot">Pilot (2 Participants)</option><option value="full">Full (15 Participants)</option></select></label>
      <label>Participant ID (Anon) <input id="pid" value="P001"></label>
      <label>Session ID <input id="sid" placeholder="Auto or Resume"></label>
      <label>Camera <select id="camSelect"></select></label>
      <label>Mode Target <select id="targetLabel"></select></label>
    </div>
    <div class="row">
      <label>Lighting <select id="light"><option>normal</option><option>low_light</option><option>backlit</option></select></label>
      <label>Background <select id="bg"><option>plain</option><option>indoor_clutter</option><option>visually_complex</option></select></label>
      <label>Hand Position <select id="ori"><option>frontal</option><option>rotated</option></select></label>
      <label>Distance <select id="dist"><option>medium</option><option>near</option><option>far</option></select></label>
      <label style="flex-direction:row;align-items:center;gap:6px;margin-top:16px"><input type="checkbox" id="consent"> Signed Consent Verified</label>
      <button onclick="startCamera()" style="margin-top:16px">Start Camera</button>
      <button onclick="loadProgress()" style="margin-top:16px">Resume / Refresh Progress</button>
    </div>
  </div>

  <div id="collectView" class="grid">
    <div class="card">
      <div class="stage">
        <video id="cam" autoplay playsinline muted></video>
        <canvas id="overlay" class="overlay"></canvas>
        <div id="countdown" class="countdown">3</div>
      </div>
      <div class="badges">
        <span id="bHand" class="badge err">Hand: Not Detected</span>
        <span id="bVis" class="badge">Visibility: --</span>
        <span id="bLight" class="badge">Lighting: --</span>
        <span id="bBlur" class="badge">Sharpness: --</span>
        <span id="bReposition" class="badge warn">Release & reposition between trials</span>
      </div>
      <div class="row">
        <button id="btnStatic" class="ok" onclick="captureStatic()">Save Static Sample</button>
        <button id="btnDyn" class="warn" style="display:none" onclick="startDynamicWithCountdown()">Record Dynamic (3s Countdown)</button>
        <button id="btnSeq" class="warn" style="display:none" onclick="toggleSequence()">Start / Stop Sequence</button>
        <button id="btnAcceptSeq" class="ok" style="display:none" onclick="commitSequence(true)">Accept Recording</button>
        <button id="btnRejectSeq" class="err" style="display:none" onclick="commitSequence(false)">Reject Recording</button>
      </div>
      <pre id="captureLog">Ready. Start camera and confirm participant consent.</pre>
    </div>

    <div class="card">
      <h4 style="margin-top:0">Participant Progress & Missing Gestures</h4>
      <pre id="progBox">Click "Resume / Refresh Progress" to load session state.</pre>
      <h4>Session Summary</h4>
      <div id="robSchedule" style="font-size:13px;color:#cbd5e1"></div>
    </div>
  </div>

  <div id="qualityView" class="card" style="display:none">
    <h3 style="margin-top:0">Dataset Quality & Completeness Dashboard</h3>
    <pre id="qualityBox">Loading...</pre>
  </div>
</div>

<script>
const STATIC_24 = "ABCDEFGHIKLMNOPQRSTUVWXY".split("");
const DYNAMIC_LABELS = ["J","Z","STATIC_I","STATIC_D","NON_TARGET_MOTION","TRANSITION"];
const SEQ_PHRASES = ["BOOK","HELLO","LETTER","SUCCESS","ASSESSMENT","THEQUICKBROWN"];
let currentMode = "static", stream = null, previewTimer = null, pendingSeqId = null, seqRecTimer = null;

function populateTargets(){
  const sel = document.getElementById("targetLabel");
  const list = (currentMode==="dynamic") ? DYNAMIC_LABELS : (currentMode==="sequence" ? SEQ_PHRASES : STATIC_24);
  sel.innerHTML = list.map(x=>`<option value="${x}">${x}</option>`).join("");
  document.getElementById("btnStatic").style.display = (currentMode==="static"||currentMode==="robustness") ? "" : "none";
  document.getElementById("btnDyn").style.display = (currentMode==="dynamic") ? "" : "none";
  document.getElementById("btnSeq").style.display = (currentMode==="sequence") ? "" : "none";
  document.getElementById("robSchedule").innerHTML = (currentMode==="robustness")
    ? "<b>Balanced Robustness Matrix:</b> Cycle Lighting (normal/low_light/backlit) × Background (plain/indoor_clutter/visually_complex) × Position (frontal/rotated) × Distance (near/medium/far)."
    : "Static excludes J & Z. Release and reposition hand between trials.";
}

function setMode(m, btn){
  currentMode = m;
  document.querySelectorAll(".tab").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("collectView").style.display = "grid";
  document.getElementById("qualityView").style.display = "none";
  populateTargets();
}

async function showQuality(btn){
  document.querySelectorAll(".tab").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("collectView").style.display = "none";
  document.getElementById("qualityView").style.display = "block";
  const r = await fetch(`/api/quality_report?profile=${profile.value}`);
  document.getElementById("qualityBox").textContent = JSON.stringify(await r.json(), null, 2);
}

async function listCameras(){
  const devs = await navigator.mediaDevices.enumerateDevices();
  const cams = devs.filter(d=>d.kind==="videoinput");
  camSelect.innerHTML = cams.map((c,i)=>`<option value="${c.deviceId}">${c.label||("Camera "+(i+1))}</option>`).join("");
}

async function startCamera(){
  if(stream) stream.getTracks().forEach(t=>t.stop());
  const devId = camSelect.value;
  stream = await navigator.mediaDevices.getUserMedia({video: devId ? {deviceId:{exact:devId},width:1280,height:720} : {width:1280,height:720}});
  cam.srcObject = stream;
  await listCameras();
  if(previewTimer) clearInterval(previewTimer);
  previewTimer = setInterval(runPreview, 250);
}

function grabCleanFrame(){
  const c = document.createElement("canvas");
  c.width = cam.videoWidth || 640; c.height = cam.videoHeight || 480;
  c.getContext("2d").drawImage(cam, 0, 0);
  return c.toDataURL("image/jpeg", 0.95);
}

async function runPreview(){
  if(!stream || !cam.videoWidth) return;
  const r = await fetch("/api/preview_frame", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({frame:grabCleanFrame()})});
  const d = await r.json();
  const ov = document.getElementById("overlay");
  ov.width = cam.videoWidth; ov.height = cam.videoHeight;
  const ctx = ov.getContext("2d");
  ctx.clearRect(0,0,ov.width,ov.height);
  if(d.hand_detected && d.bbox){
    const [x,y,w,h] = d.bbox;
    ctx.strokeStyle = "#10b981"; ctx.lineWidth = 3; ctx.strokeRect(x,y,w,h);
    (d.landmarks_px||[]).forEach(([lx,ly])=>{ ctx.fillStyle="#ef4444"; ctx.beginPath(); ctx.arc(lx,ly,4,0,Math.PI*2); ctx.fill(); });
  }
  bHand.className = "badge " + (d.hand_detected ? "ok" : "err");
  bHand.textContent = d.hand_detected ? `Hand: ${d.handedness}` : "Hand: Not Detected";
  bVis.textContent = `Visibility: ${(d.visibility*100).toFixed(0)}%`;
  bLight.textContent = `Lighting: ${d.lighting_status}`;
  bBlur.textContent = `Sharpness: ${d.sharpness_status}`;
}

function ensureSid(){ if(!sid.value.trim()) sid.value = "S_" + Math.floor(Date.now()/1000); return sid.value.trim(); }

async function loadProgress(){
  const r = await fetch(`/api/progress/${pid.value.trim()}?profile=${profile.value}`);
  const d = await r.json();
  progBox.textContent = JSON.stringify(d, null, 2);
  if(!sid.value.trim() && d.sessions_recorded && d.sessions_recorded.length) sid.value = d.sessions_recorded[d.sessions_recorded.length-1];
}

async function captureStatic(){
  const body = {participant_id:pid.value.trim(),session_id:ensureSid(),device_id:camSelect.value||"webcam",gesture_label:targetLabel.value,lighting:light.value,background:bg.value,orientation:ori.value,distance:dist.value,consent_verified:consent.checked,mode:currentMode,frame:grabCleanFrame()};
  const r = await fetch("/api/collect/static", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  const d = await r.json();
  captureLog.textContent = JSON.stringify(d, null, 2);
  if(d.success){ bReposition.textContent = "Saved! Release & reposition hand"; loadProgress(); }
}

async function startDynamicWithCountdown(){
  const cd = document.getElementById("countdown");
  cd.style.display = "flex";
  for(const n of [3,2,1]){ cd.textContent = n; await new Promise(res=>setTimeout(res, 750)); }
  cd.style.display = "none";
  pendingSeqId = "DYN_" + Date.now();
  captureLog.textContent = "Recording dynamic gesture (2.5s)...";
  seqRecTimer = setInterval(async()=>{
    await fetch("/api/collect/sequence_frame",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sequence_id:pendingSeqId,frame:grabCleanFrame(),timestamp:performance.now()/1000,save_raw:true})});
  }, 80);
  setTimeout(()=>{
    clearInterval(seqRecTimer);
    captureLog.textContent = "Recording captured. Click Accept or Reject.";
    btnAcceptSeq.style.display = ""; btnRejectSeq.style.display = "";
  }, 2500);
}

function toggleSequence(){
  if(!pendingSeqId){
    pendingSeqId = "SEQ_" + Date.now();
    seqRecTimer = setInterval(async()=>{
      await fetch("/api/collect/sequence_frame",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sequence_id:pendingSeqId,frame:grabCleanFrame(),timestamp:performance.now()/1000,save_raw:false})});
    }, 80);
    captureLog.textContent = "Recording continuous sequence... Click Start/Stop again to finish.";
  } else {
    clearInterval(seqRecTimer);
    captureLog.textContent = "Sequence captured. Click Accept or Reject.";
    btnAcceptSeq.style.display = ""; btnRejectSeq.style.display = "";
  }
}

async function commitSequence(accept){
  btnAcceptSeq.style.display = "none"; btnRejectSeq.style.display = "none";
  const r = await fetch("/api/collect/sequence_commit", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({sequence_id:pendingSeqId,accept,participant_id:pid.value.trim(),session_id:ensureSid(),mode:currentMode,label:targetLabel.value,lighting:light.value,background:bg.value,consent_verified:consent.checked})});
  captureLog.textContent = JSON.stringify(await r.json(), null, 2);
  pendingSeqId = null; loadProgress();
}

populateTargets();
if(navigator.mediaDevices) listCameras().catch(()=>{});
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/progress/<participant_id>", methods=["GET"])
def api_progress(participant_id: str):
    profile = request.args.get("profile", "pilot")
    return jsonify(compute_participant_progress(participant_id, profile_name=profile))


@app.route("/api/quality_report", methods=["GET"])
def api_quality_report():
    profile = request.args.get("profile", "pilot")
    return jsonify(compute_global_quality_report(profile_name=profile))


@app.route("/api/preview_frame", methods=["POST"])
def api_preview_frame():
    data = request.get_json(silent=True) or {}
    frame = _decode_b64_bgr(data.get("frame", ""))
    if frame is None:
        return jsonify({"hand_detected": False}), 400
    clean = cv2.flip(frame, 1)
    dets = get_detector().detect(clean)
    gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    light_status = "OK" if 45 <= brightness <= 220 else ("Too Dark" if brightness < 45 else "Overexposed")
    sharp_status = "Sharp" if sharpness >= 40.0 else "Blurry"

    if not dets:
        return jsonify({
            "hand_detected": False,
            "visibility": 0.0,
            "lighting_status": light_status,
            "sharpness_status": sharp_status,
        })
    d = dets[0]
    roi = extract_roi(clean, d.bbox, img_size=300, strategy="adaptive", landmarks_px=d.landmarks_px)
    return jsonify({
        "hand_detected": True,
        "handedness": d.handedness,
        "bbox": list(d.bbox),
        "landmarks_px": d.landmarks_px[:, :2].round(1).tolist(),
        "visibility": roi.hand_visibility_ratio,
        "lighting_status": light_status,
        "sharpness_status": sharp_status,
    })


@app.route("/api/collect/static", methods=["POST"])
def api_collect_static():
    data = request.get_json(silent=True) or {}
    out_root = ROOT / "research_data"
    if not data.get("consent_verified"):
        _record_rejection(out_root, {"mode": "static", "rejection_reason": "missing_consent", "timestamp": time.time()})
        return jsonify({"success": False, "error": "Consent verification is required."}), 400

    pid = str(data.get("participant_id", "")).strip()
    sid = str(data.get("session_id", "")).strip() or f"S_{int(time.time())}"
    label = str(data.get("gesture_label", "")).strip().upper()
    if not pid or label not in STATIC_24_CLASSES:
        _record_rejection(out_root, {"participant_id": pid, "label": label, "rejection_reason": "invalid_static_label_or_pid", "timestamp": time.time()})
        return jsonify({"success": False, "error": "Valid participant_id and 24-class static label (excluding J/Z) required."}), 400

    frame = _decode_b64_bgr(data.get("frame", ""))
    if frame is None:
        _record_rejection(out_root, {"participant_id": pid, "label": label, "rejection_reason": "invalid_frame", "timestamp": time.time()})
        return jsonify({"success": False, "error": "Invalid frame"}), 400

    clean_frame = cv2.flip(frame, 1)
    dets = get_detector().detect(clean_frame)
    if not dets:
        _record_rejection(out_root, {"participant_id": pid, "session_id": sid, "label": label, "rejection_reason": "missing_hand", "timestamp": time.time()})
        return jsonify({"success": False, "error": "Rejected: no hand detected.", "rejection_reason": "missing_hand"}), 422

    det = dets[0]
    roi_res = extract_roi(clean_frame, det.bbox, img_size=300, strategy="adaptive", landmarks_px=det.landmarks_px)
    if not roi_res.valid or roi_res.crop is None:
        _record_rejection(out_root, {"participant_id": pid, "session_id": sid, "label": label, "rejection_reason": f"invalid_roi:{roi_res.reason}", "timestamp": time.time()})
        return jsonify({"success": False, "error": f"Rejected ROI: {roi_res.reason}", "rejection_reason": roi_res.reason}), 422

    gray_roi = cv2.cvtColor(roi_res.crop, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    if blur_var < 25.0:
        _record_rejection(out_root, {"participant_id": pid, "session_id": sid, "label": label, "rejection_reason": "severe_blur", "blur_var": blur_var, "timestamp": time.time()})
        return jsonify({"success": False, "error": f"Rejected: severe blur (Laplacian var={blur_var:.1f}).", "rejection_reason": "severe_blur"}), 422

    ts = time.time()
    prev_ts = _last_capture_time_by_session.get(f"{pid}_{sid}_{label}", 0.0)
    if (ts - prev_ts) < 0.8:
        _record_rejection(out_root, {"participant_id": pid, "session_id": sid, "label": label, "rejection_reason": "burst_too_fast_reposition_hand", "timestamp": ts})
        return jsonify({"success": False, "error": "Too fast: release and reposition your hand between trials (>= 0.8s).", "rejection_reason": "burst_too_fast_reposition_hand"}), 429
    _last_capture_time_by_session[f"{pid}_{sid}_{label}"] = ts

    static_root = out_root / "static"
    raw_dir = static_root / "raw_frames" / pid / sid / label
    roi_dir = static_root / "roi_crops" / pid / sid / label
    lm_dir = static_root / "landmarks" / pid / sid / label
    for d in (raw_dir, roi_dir, lm_dir):
        d.mkdir(parents=True, exist_ok=True)

    sample_id = f"{pid}_{sid}_{label}_{int(ts * 1000)}_{uuid.uuid4().hex[:4]}"
    raw_path = raw_dir / f"{sample_id}.jpg"
    roi_path = roi_dir / f"{sample_id}.jpg"
    lm_path = lm_dir / f"{sample_id}.npz"

    cv2.imwrite(str(raw_path), clean_frame)
    cv2.imwrite(str(roi_path), roi_res.crop)
    np.savez_compressed(lm_path, landmarks_norm=det.landmarks_norm, landmarks_px=det.landmarks_px, bbox=np.array(det.bbox, dtype=np.int32))

    rec = {
        "sample_id": sample_id,
        "participant_id": pid,
        "session_id": sid,
        "trial_id": int(ts * 1000),
        "capture_group_id": f"{pid}_{sid}_{label}_{int(ts)}",
        "device_id": str(data.get("device_id", "browser_webcam")),
        "resolution": f"{clean_frame.shape[1]}x{clean_frame.shape[0]}",
        "timestamp_sec": ts,
        "lighting": data.get("lighting", "normal"),
        "background": data.get("background", "plain"),
        "handedness": det.handedness,
        "orientation": data.get("orientation", "frontal"),
        "distance": data.get("distance", "medium"),
        "gesture_label": label,
        "recording_mode": data.get("mode", "static"),
        "consent_status": "VERIFIED_CONSENT",
        "landmark_detected": True,
        "blur_laplacian_var": round(blur_var, 2),
        "raw_frame_path": str(raw_path.relative_to(ROOT)),
        "roi_crop_path": str(roi_path.relative_to(ROOT)),
        "landmark_path": str(lm_path.relative_to(ROOT)),
    }
    with open(static_root / "metadata.jsonl", "a", encoding="utf-8") as mf:
        mf.write(json.dumps(rec) + "\n")

    return jsonify({"success": True, "sample_id": sample_id, "blur_laplacian_var": round(blur_var, 2)})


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
    buf = _active_sequences.setdefault(seq_id, {"landmarks": [], "timestamps": [], "frames": []})
    buf["landmarks"].append(lm)
    buf["timestamps"].append(float(data.get("timestamp", time.monotonic())))
    if data.get("save_raw", False):
        buf["frames"].append(clean)
    return jsonify({"success": True, "frames": len(buf["landmarks"])})


@app.route("/api/collect/sequence_commit", methods=["POST"])
def api_sequence_commit():
    data = request.get_json(silent=True) or {}
    out_root = ROOT / "research_data"
    seq_id = str(data.get("sequence_id", "")).strip()
    buf = _active_sequences.pop(seq_id, None)
    if not data.get("accept", True):
        _record_rejection(out_root, {"sequence_id": seq_id, "rejection_reason": "user_rejected_recording", "timestamp": time.time()})
        return jsonify({"success": False, "rejected": True, "reason": "user_rejected_recording"})
    if not data.get("consent_verified"):
        _record_rejection(out_root, {"sequence_id": seq_id, "rejection_reason": "missing_consent", "timestamp": time.time()})
        return jsonify({"success": False, "error": "Consent verification required."}), 400
    if not buf or not buf["landmarks"]:
        return jsonify({"success": False, "error": "No frames buffered"}), 400

    pid = str(data.get("participant_id", "P001")).strip()
    sid = str(data.get("session_id", "S_0")).strip()
    mode = data.get("mode", "dynamic")
    label = str(data.get("label", "J")).strip().upper()
    subdir = "dynamic" if mode == "dynamic" else "sequences"
    sub_root = out_root / subdir
    seq_dir = sub_root / "sequences" / pid / sid / label
    seq_dir.mkdir(parents=True, exist_ok=True)
    npz_path = seq_dir / f"{seq_id}.npz"
    np.savez_compressed(npz_path, landmarks_norm=np.stack(buf["landmarks"], axis=0), timestamps_sec=np.array(buf["timestamps"], dtype=np.float64))

    raw_dir = None
    if buf["frames"]:
        raw_dir = sub_root / "raw_frames" / pid / sid / label / seq_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        for idx, fr in enumerate(buf["frames"]):
            cv2.imwrite(str(raw_dir / f"frame_{idx:04d}.jpg"), fr)

    rec = {
        "sequence_id": seq_id,
        "participant_id": pid,
        "session_id": sid,
        "gesture_label": label if mode == "dynamic" else None,
        "target_phrase": label if mode != "dynamic" else None,
        "lighting": data.get("lighting", "normal"),
        "background": data.get("background", "plain"),
        "num_frames": len(buf["landmarks"]),
        "duration_sec": round(float(buf["timestamps"][-1] - buf["timestamps"][0]), 4) if len(buf["timestamps"]) > 1 else 0.0,
        "consent_status": "VERIFIED_CONSENT",
        "sequence_path": str(npz_path.relative_to(ROOT)),
        "raw_frames_dir": str(raw_dir.relative_to(ROOT)) if raw_dir else None,
    }
    with open(sub_root / "metadata.jsonl", "a", encoding="utf-8") as mf:
        mf.write(json.dumps(rec) + "\n")
    return jsonify({"success": True, "sequence_id": seq_id, "num_frames": len(buf["landmarks"])})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
