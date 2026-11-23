"""마우스만으로 하는 코트 캘리브레이션: 카메라당 7번 클릭 (카메라 쪽 5점 + 먼 쪽 코너 2점).

호모그래피 하나로는 두 하프를 다 맞출 수 없으므로(카메라가 낮아서 야외 코트의 약간의 굴곡에도 먼 하프가
어긋남) 카메라마다 두 개를 둔다
  H_near: 이미지 px -> 코트 m, 카메라 쪽 하프(선수를 추적하는 영역)에서 유효 - 카메라 쪽 5점으로 구함
  H_far:  이미지 px -> 코트 m, 하프라인 너머에서 유효(다른 카메라가 못 보는 곳을 채움).
          먼 쪽 코너 2점으로 시작하고, refine.py가 하프라인 위의 모든 점은 H_near가 놓은 자리에 고정한 채
          코너와 흰 선에 맞추므로, 두 호모그래피가 하프라인 전체에서 일치한다.

사용법: python calibrate.py camera1.mp4 camera2.mp4 [--auto] [--mirror] [--force] [--court 38x18]  (이미지도 가능; "-"는 해당 카메라 건너뜀, 예: - camera2.mp4)
  --auto: 자동 인식 후보(calib_service.find_court: 세그멘테이션 -> 키포인트 -> 자세 탐색)를 먼저 보여 준다 (y = 승인, n 또는 실패 = 7클릭).
  --force: 그 카메라의 결과(H_cam, H_cam_refined, calib_cam)가 이미 있어도 다시 보정한다. 기존 파일은 .bak으로 옮긴다.
           없으면 멈춘다: FUTSAL_MATCH를 안 정하면 1008 결과를 덮어쓰게 되기 때문.
  t=60 s에서 시작(영상 처음 ~30 s 동안 폰이 움직였음). 랜드마크를 아무도 가리지 않는 프레임을 고른다:
  a/d = -/+ 10 s, z/c = -/+ 1 s (첫 클릭 전에만).
  좌/우는 화면에 보이는 기준. 미니맵(왼쪽 아래)에 다음 점이 빨간색으로 표시된다.
  "half" = 카메라가 바라보는 골대: cam1은 동쪽 골대(x=+20), cam2는 서쪽 골대(x=-20); h로 뒤집는다.
  보이는 사이드라인이 화면 왼쪽이면(카메라가 반대쪽 모서리, 1103 촬영) f로 좌우를 바꾼다: 미니맵과 점 이름이 바뀐다.
  기본은 7클릭 후 Enter. 8, 9번은 선택 확인 클릭: 찍으면 10 m 지점 오클릭까지 드러난다. 각 클릭의 재투영 잔차(px)가
  표시되고 5 px를 넘는 클릭은 빨간색으로 다시 찍기를 권한다. 안 보이면 s로 건너뛴다.
키: 왼쪽 클릭 = 빨간 점 찍기, s = 확인 클릭 건너뛰기, u = 되돌리기, h = 방향 뒤집기(첫 클릭 전), f = 좌우 반전(첫 클릭 전), m = 도움말 숨기기/보이기,
    Enter = 확정, q = 종료.
카메라별 출력: out/<회차>/H_cam<N>.json, frame_cam<N>.jpg, H_cam<N>_overlay.jpg (회차 = 환경변수 FUTSAL_MATCH, 기본 1008). 그다음 refine.py를 실행한다.
"""
import json
import os
import sys
from dataclasses import asdict

import cv2
import numpy as np

import calib_service as svc
from auto_init import median_of
from calib_core import (MISCLICK_PX, REQUIRED_CLICKS, Source, backup_name, click_landmarks, click_residuals_px, draw_overlay,
                        manual_json, manual_result, match_dir, out_path)
from court import DEFAULT_SPEC, CourtSpec, court_lines


class Calibrator:
    def __init__(self, frame, half, spec=DEFAULT_SPEC):
        self.frame = frame
        self.half = half
        self.spec = spec
        self.mirror = False
        self.lms = click_landmarks(spec)
        self.t = 0.0
        self.show_map = True
        self.mouse = None  # 돋보기용 마지막 커서 위치
        self.clicks = []
        self.result = None  # {"near": (H, world, err), "far": (H, world, err)}
        self.residuals = {}  # 클릭 번호 -> 재투영 잔차 (px)

    @property
    def done(self):
        return len(self.clicks) == len(self.lms)

    @property
    def ready(self):
        """필수 7클릭이 끝났다 (나머지 확인 클릭은 찍거나 s로 건너뛰거나 Enter로 생략)."""
        return len(self.clicks) >= REQUIRED_CLICKS

    def _solve(self):
        self.result = manual_result(self.clicks, self.lms, self.half, self.spec) if self.ready else None
        self.residuals = click_residuals_px(self.result, self.clicks, self.lms) if self.result else {}

    @property
    def suspicious(self):
        """재투영 잔차가 MISCLICK_PX를 넘는 클릭 번호 (0부터)."""
        return sorted(i for i, r in getattr(self, "residuals", {}).items() if r > MISCLICK_PX)

    def click(self, x, y):
        if not self.done:
            self.clicks.append((x, y))
            self._solve()

    def skip(self):
        """다음 점이 선택 확인 클릭이면 건너뛴다 (화면에 안 보일 때)."""
        if not self.done and self.lms[len(self.clicks)].get("optional"):
            self.clicks.append(None)
            self._solve()

    def undo(self):
        if self.clicks:
            self.clicks.pop()
            self._solve()

    def flip(self):
        if not self.clicks:
            self.half = "west" if self.half == "east" else "east"

    def toggle_mirror(self):
        """보이는 사이드라인이 화면 왼쪽인 배치용: 클릭 순서의 좌우를 바꾼다 (첫 클릭 전)."""
        if not self.clicks:
            self.mirror = not self.mirror
            self.lms = click_landmarks(self.spec, self.mirror)

    def _minimap(self, view):
        x0, w, h = 20, 120, 240  # 카메라가 보는 방향의 코트 전체: 먼 골대가 위, 카메라 쪽 골대가 아래
        L, W = self.spec.length, self.spec.width
        y0 = view.shape[0] - h - 110
        cv2.rectangle(view, (x0 - 10, y0 - 10), (x0 + 640, y0 + h + 100), (0, 0, 0), -1)

        def to_map(x, y):
            return int(x0 + (W / 2 - y) / W * w), int(y0 + (L / 2 - x) / L * h)

        for line in court_lines(self.spec):
            cv2.polylines(view, [np.array([to_map(x, y) for x, y in line], np.int32)], False, (130, 130, 130), 1)
        i_next = len(self.clicks)
        for i, lm in enumerate(self.lms):
            px, py = to_map(*lm["xy"])
            color = (0, 200, 0) if i < i_next else (0, 0, 255) if i == i_next else (200, 200, 200)
            cv2.circle(view, (px, py), 8, color, -1)
            cv2.putText(view, str(i + 1), (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tx = x0 + w + 25
        if self.suspicious:
            msg = "CHECK click " + ", ".join(str(i + 1) for i in self.suspicious) + f" (> {MISCLICK_PX:g} px off) - u: undo"
        elif self.done:
            msg = "Enter: accept   u: undo"
        elif self.lms[i_next].get("optional"):
            msg = f"optional {i_next + 1}/{len(self.lms)}: {self.lms[i_next]['name']}  (s: skip, Enter: accept)"
        else:
            msg = f"click {i_next + 1}/{len(self.lms)}: {self.lms[i_next]['name']}"
        side = "LEFT (mirrored, f)" if self.mirror else "right (f: mirror)"
        cv2.putText(view, f"facing the {self.half} goal   near sideline: {side}", (tx, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(view, msg, (tx, y0 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if not self.done and self.lms[i_next]["kind"] == "line":
            cv2.putText(view, "(anywhere ON the line - no marking needed)", (tx, y0 + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(view, f"t={self.t:.0f}s  a/d: -/+10s  z/c: -/+1s (before clicking)", (tx, y0 + h + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    def render(self):
        if self.result:
            view = draw_overlay(self.frame, self.result["near"][0], self.result["far"][0], self.half, self.spec)
        else:
            view = self.frame.copy()
        for i, c in enumerate(self.clicks):
            if c is None:
                continue
            bad = i in self.suspicious
            cv2.circle(view, tuple(map(int, c)), 7, (0, 0, 255) if bad else (0, 255, 0), -1)
            r = getattr(self, "residuals", {}).get(i)
            label = str(i + 1) + (f" {r:.1f}px" if r is not None else "")
            cv2.putText(view, label, (int(c[0]) + 10, int(c[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255) if bad else (0, 255, 255), 2)
        if self.show_map:
            self._minimap(view)
        self._magnifier(view)
        return view

    def _magnifier(self, view, half_size=40, zoom=5):
        """커서 아래 영역을 확대해 화면 반대편에 보여준다. 먼 코너도 픽셀 단위로 클릭할 수 있게."""
        if self.mouse is None:
            return
        x, y = self.mouse
        h, w = self.frame.shape[:2]
        x0, y0 = min(max(x - half_size, 0), w - 2 * half_size), min(max(y - half_size, 0), h - 2 * half_size)
        crop = view[y0:y0 + 2 * half_size, x0:x0 + 2 * half_size]
        big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        cx, cy = (x - x0) * zoom + zoom // 2, (y - y0) * zoom + zoom // 2
        cv2.line(big, (cx, 0), (cx, big.shape[0]), (0, 255, 255), 1)
        cv2.line(big, (0, cy), (big.shape[1], cy), (0, 255, 255), 1)
        cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), (255, 255, 255), 2)
        bx = 10 if x > w // 2 else w - 10 - big.shape[1]  # 커서 반대편, 먼 코트 끝선 아래
        view[200:200 + big.shape[0], bx:bx + big.shape[1]] = big

    def to_json(self, video=None):
        return manual_json(self.result, self.clicks, self.lms, self.half, self.spec, video, self.t, self.mirror)

    def save(self, out_json, video=None):
        # 파일 이름만 바꾼다: 경로 전체를 replace하면 폴더 이름의 "H_"까지 바뀌어 없는 폴더에 저장된다
        folder, name = os.path.split(out_json)
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(folder, stem.replace("H_", "frame_", 1) + ".jpg"), self.frame)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(self.to_json(video), f, indent=2)
        cv2.imwrite(os.path.join(folder, stem + "_overlay.jpg"), self.render())


OUTPUT_NAMES = ("H_cam{n}.json", "H_cam{n}_refined.json", "calib_cam{n}.json")


def check_outputs(n, out_dir, force=False):
    """카메라 n의 기존 결과 파일 목록. 있는데 force가 아니면 멈춘다: 회차를 안 정하면 1008 결과를 덮어쓰고,
    새 클릭(H_cam)을 저장해도 옛 calib_cam / H_cam_refined가 남아 있으면 court_map이 그것을 계속 쓴다."""
    existing = [p for p in (os.path.join(out_dir, name.format(n=n)) for name in OUTPUT_NAMES) if os.path.exists(p)]
    if existing and not force:
        match = os.environ.get("FUTSAL_MATCH") or "(지정 안 함 -> 1008)"
        raise SystemExit(f"{out_dir}에 이미 cam{n} 결과가 있습니다: {', '.join(os.path.basename(p) for p in existing)}.\n"
                         f"  다른 경기면 FUTSAL_MATCH를 정하세요 (지금 {match}).\n"
                         "  같은 경기를 다시 보정하려면 --force (기존 파일은 .bak으로 옮기고, 그다음 refine.py와 track.py를 다시 돌립니다)")
    return existing


def retire_outputs(paths):
    """옛 결과를 <이름>.bak(이미 있으면 .bak1 ...)으로 옮긴다 (지우지 않는다)."""
    for p in paths:
        if os.path.exists(p):
            os.replace(p, backup_name(p))


def auto_candidate(path, half, spec, mirror=False, log=lambda *_: None):
    """calib_service.find_court(세그멘테이션 -> 키포인트 -> 자세 탐색)로 자동 후보. (결과, 저장할 dict 또는 None).
    좌우 배치(mirror)와 먼 하프 모델(far_model)은 모델이 정한 값을 쓰고, 자세 탐색처럼 모르면 --mirror를 따른다.
    행렬은 calib_service와 같이 작업 해상도(세로 1080)에서 구해 원본 영상 픽셀로 되돌린다."""
    try:
        source = svc._open_scaled(path)
    except svc.SessionError as e:  # 세로 영상, 읽을 수 없는 프레임: 7클릭으로 넘어간다
        return {"status": "failed", "reason": str(e)}, None
    r = svc.find_court(source, half, spec, log=log)
    if r["status"] != "ok":
        return r, None
    found = r.get("mirror")
    d = {"half": half, "video": path, "t_sec": r["t_sec"], "spec": asdict(spec), "source": "auto",
         "mirror": bool(mirror if found is None else found),
         "H_near": svc._to_original(r["H_near"], source.scale), "H_far": svc._to_original(r["H_far"], source.scale)}
    if r.get("far_model"):
        d["far_model"] = r["far_model"]
    return r, d


def review_auto(n, path, half, spec, mirror=False):
    """자동 인식 후보를 보여 준다. (승인했나, 7클릭에 쓸 좌우 배치). y = 승인(저장), n = 7클릭으로 진행.
    n으로 넘어가도 자동 인식이 정한 좌우 배치를 7클릭 화면에 넘긴다 (--mirror를 빠뜨린 1103 배치)."""
    print(f"cam{n}: 자동 인식 중 (세그멘테이션 모델이 있으면 약 1분, 없으면 몇 분)...", flush=True)
    r, d = auto_candidate(path, half, spec, mirror, log=lambda m: print(m, flush=True))
    if d is None:
        reason = r.get("reason") or f"{r['status']}, {r.get('votes', 0)}/{r.get('windows', 0)}표"
        print(f"cam{n}: 자동 인식 실패 ({reason}) -> 7클릭으로 진행")
        return False, bool(mirror if r.get("mirror") is None else r["mirror"])
    frame = median_of(Source(path), r["t_sec"])
    win = f"cam{n} auto ({r.get('method', 'pose_grid')}) - y: accept, n: manual"
    view = draw_overlay(frame, np.array(d["H_near"]), np.array(d["H_far"]), half, spec)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    while True:
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("y"), ord("n")):
            break
    cv2.destroyWindow(win)
    if key == ord("n"):
        return False, d["mirror"]
    os.makedirs(match_dir(), exist_ok=True)
    retire_outputs(check_outputs(n, match_dir(), force=True))  # main이 이미 --force를 확인했다
    cv2.imwrite(out_path(f"frame_cam{n}.jpg"), frame)
    cv2.imwrite(out_path(f"H_cam{n}_overlay.jpg"), view)
    for name in (out_path(f"H_cam{n}.json"), out_path(f"H_cam{n}_refined.json")):  # 자동 후보는 이미 흰 선에 맞춰져 있다
        with open(name, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
    print(f"cam{n}: 자동 후보 승인 -> out/H_cam{n}_refined.json")
    return True, d["mirror"]


def run_camera(n, path, half, t=60.0, spec=DEFAULT_SPEC, mirror=False):  # 처음 ~30 s 동안은 두 폰 모두 아직 조정 중이었음
    src = Source(path)
    cal = Calibrator(src.frame_at(t), half, spec)
    cal.t = t
    if mirror:
        cal.toggle_mirror()
    win = f"cam{n} - {os.path.basename(path)}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    def on_mouse(ev, x, y, *_):
        cal.mouse = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            cal.click(x, y)

    cv2.setMouseCallback(win, on_mouse)
    steps = {ord("a"): -10, ord("d"): 10, ord("z"): -1, ord("c"): 1}
    while True:
        cv2.imshow(win, cal.render())
        key = cv2.waitKey(30) & 0xFF
        if key in steps and src.is_video and not cal.clicks:
            new_t = min(max(cal.t + steps[key], 0), src.duration - 1)
            frame = src.frame_at(new_t)
            if frame is not None:
                cal.frame, cal.t = frame, new_t
        elif key == ord("u"):
            cal.undo()
        elif key == ord("s"):
            cal.skip()
        elif key == ord("h"):
            cal.flip()
        elif key == ord("f"):
            cal.toggle_mirror()
        elif key == ord("m"):
            cal.show_map = not cal.show_map
        elif key == ord("q"):
            cv2.destroyWindow(win)
            return False
        elif key == 13 and cal.result and cal.ready:
            os.makedirs(match_dir(), exist_ok=True)
            retire_outputs(check_outputs(n, match_dir(), force=True))  # main이 이미 --force를 확인했다
            cal.save(out_path(f"H_cam{n}.json"), video=path)
            print(f"cam{n}: facing {cal.half}, t={cal.t:.0f}s -> out/H_cam{n}.json")
            cv2.destroyWindow(win)
            return True


if __name__ == "__main__":
    args = sys.argv[1:]
    spec = DEFAULT_SPEC
    if "--court" in args:  # 예: --court 38x18 (길이x폭, 미터)
        i = args.index("--court")
        spec = CourtSpec(*map(float, args[i + 1].lower().split("x")))
        del args[i:i + 2]
    mirror = "--mirror" in args  # 보이는 사이드라인이 화면 왼쪽인 배치(1103)로 시작 (창에서 f와 같음)
    if mirror:
        args.remove("--mirror")
    use_auto = "--auto" in args  # 자동 후보를 먼저 보여 주고 y/n으로 고른다
    if use_auto:
        args.remove("--auto")
    force = "--force" in args  # 이미 있는 결과를 .bak으로 옮기고 다시 보정
    if force:
        args.remove("--force")
    cams = [(n, path, half) for n, (path, half) in enumerate(zip(args[:2], ("east", "west")), start=1) if path != "-"]
    for n, _, _ in cams:  # 창을 열기 전에: 다른 회차 결과를 덮어쓰지 않게
        check_outputs(n, match_dir(), force)
    for n, path, half in cams:  # "-"인 카메라는 기존 캘리브레이션 유지
        accepted, cam_mirror = review_auto(n, path, half, spec, mirror) if use_auto else (False, mirror)
        if accepted:
            continue
        if not run_camera(n, path, half, spec=spec, mirror=cam_mirror):
            break
