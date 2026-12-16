# Futnet (tennis-ballon) support for NitoMatch — design

Status: **draft for approval** (2026-12-16). Owner: contributor adding futnet upstream.
Engine family: standalone module (`backend/nitomatch/sports/futnet/`), following the
football/goalkeeper precedent — see "Approaches".

## 1. Intent and why

NitoMatch analyses badminton and five-a-side football today. The owner wants **futnet
(tennis-ballon)** supported, ultimately proposed as a pull request to
`nitocode/nitomatch`. Their concrete first goal: **track the players on the court with a
2D top-down projection**, and, by the end of the journey, **a heatmap per player at the
end of each set**.

The work is done in small increments, each demo-able and PR-able, because the repo's own
multi-sport proposal (`docs/architecture.md`, the `Sport` contract) is still a proposal and
has not been implemented; futnet must not wait for it, and must not block it.

## 2. Goals

1. **Increment 1 — socle**: futnet court model (FFF dimensions, court-as-data), lens-fit
   calibration on named marks (volleyball/#33 path), player detection + tracking (1 to 3
   per side), **top-down 2D view** of the match (live in the app), player trajectories
   stored in the match file.
2. **Increment 2 — heatmaps**: per-set, per-player heatmaps (set boundaries marked by hand
   first), shown over the top view and exported.
3. **Increment 3 — ball**: ball detection/tracking, touches and bounces, ball trail on the
   top view.
4. **Increment 4 — rules and score**: touches, faults, rallies and the score decoded with
   the FFF rules in a configurable match format; set boundaries then automatic.
5. Repo conventions honoured: logic tests without GPU (`backend/tests`), English code and
   docs, French/English user-facing texts, Conventional Commits, CI green (title,
   prettier, vue-tsc, ruff, pytest).
6. Every increment small enough to be its own pull request.

## 3. Non-goals (for now)

- Multi-camera fusion, 3D replay, HUD video, coaching knowledge base, referee handling,
  offside, shirt-number reading. (HUD video and coaching may come in increments ≥ 5.)
- Re-implementing or refactoring the badminton or football engines.
- Following the `Sport`-contract migration (`docs/architecture.md` §5) as a prerequisite.

## 4. Anti-goals

- Do not change badminton (`nitobad`) or football behaviour; futnet lives beside them.
- Do not hardcode one court format: futnet is played on several marked courts (see §5).
- Do not silently guess an outcome the video does not show: like the goalkeeper engine,
  prefer asking the owner (one click / one key) over inventing a result.
- Do not put futnet code inside `nitobad` (it is slated to become `sports/badminton`).

## 5. Constraints

### 5.1 The court and the game (FFF "Guide de la pratique Futnet", édition 2024)

- **Scope**: two teams of 1 to 3 players (2v2 recommended) separated by a net; the court is
  a play area plus a **clearance zone** (≥ 3 m recommended; the gymnasium diagram shows a
  2.6 m band behind each baseline where the serve is taken).
- **Court sizes** (parameterised, chosen **per set** — the owner's match alternates
  2v2 and 3v3 sets, so one session can mix court formats):
  - petit terrain (loisir/criterium): **12.8 × 6 m**;
  - grand terrain simple/double: **12.8 × 9 m** (9 m per side of the net);
  - grand terrain triple: **18 × 9 m** — the same rectangle as an indoor volleyball
    court, which is why the volleyball calibration path (#33) is the right starting point.
- **Net**: 1.10 m high; the mobile kit net is 6 m wide, i.e. narrower than a 9 m court —
  vertical 1.10 m "mires" mark the court limits at the net plane. Touching the net is a
  fault; a ball touching the net keeps play going, except on serve.
- **Touches**: doubles/triples **3 per team** (return in 1 or 2, no consecutive touches by
  the same player); singles **2 per team** (return in 1).
- **Point**: when the ball cannot be returned, or on an opponent fault. Faults: ball not
  bouncing inside the play area (court + lines); player touches the net or the opponent;
  ball passing into the opponent camp **in the air after a bounce** without being touched;
  ball bouncing twice consecutively in the opponent camp.
- **Serve**: toss decides serve/receive; the point winner serves next; one attempt only;
  served from behind the line, directly from the volley, after a bounce, smashed, or with
  the ball on the ground. Singles competition: cross-court serve, right on even score,
  left on odd. Bounce on the receiver's side mandatory (loisir/criterium); competition
  allows the receiver to take it before it lands.
- **Bounces**: loisir: two non-consecutive bounces, usable anywhere in the exchange;
  criterium/competition: men one bounce, women and U18-and-below two non-consecutive.
- **Score**: loisir/criterium: **one set of 15 points**, 2-point margin up to 21;
  criterium/competition: **two sets of 11 points**, 2-point margin up to 15.
- **Ball**: a lighter, bouncier futnet ball (Gala) or a size-5 football.
- **Markings**: thin tape/silicone lines; on volleyball lines a back line is added 6.40 m
  from the net. The court is therefore a rectangle + net line (+ optionally the serve
  band), much simpler than a badminton court.

### 5.2 The owner's match format (decided 2026-12-16)

- Play format: **alternating 2v2 (double) and 3v3 (triple) sets**, in the order
  double, triple, double, triple, double, triple — three of each, played back to back.
- Score per set: **one set to 11 points, 2-point margin up to 15** (a local variant of
  the FFF criterium format — the score model must be a configurable target/margin, not
  the fixed 15/21 or 11/15 presets alone).
- Courts: **12.8 × 9 m for the double sets, 18 × 9 m for the triple sets** — both are in
  the validation videos.
- Consequence for the design: the **session** spans the whole match, the **set** carries
  its own court format, players-per-side and score target; calibration may be reused
  across sets when the camera did not move (the court markings change, the camera does
  not), but the model must not assume it.

### 5.3 Engineering constraints

- **One fixed camera** (tripod/phone, 1080p recommended), whole court + clearance in
  frame — same filming assumptions as badminton.
- Players **leave the court** to chase the ball (clearance zone): the tracker's "stays near
  the court" prior must cover court + clearance, not the court alone.
- Reuse what already exists and is shared: `nitobad.device`, `nitobad.encoders`, the job
  queue pattern, the `match.json` envelope and the exchange bundles. Pose detection
  (YOLO11-pose / RF-DETR, 17 COCO keypoints) is sport-agnostic and reused as-is.
- Tests must run **without models or GPU** (`backend/tests`); CI checks the PR title
  convention, prettier, vue-tsc build, ruff and pytest.
- User-facing texts in French and English (`frontend/src/i18n/`, backend `i18n`); code,
  comments, commits and docs in English.

## 6. Approaches

- **A — "contract first"**: execute the `docs/architecture.md` migration
  (`nitobad` → `nitomatch/core` + `sports/badminton`, then extract `ScoringRules` and
  `FlightModel`), then implement futnet as the first `Sport`-contract implementation.
  *Rejected for now*: the migration is a large refactor of an engine the maintainers have
  not committed to yet (the doc is a proposal), it would delay increment 1 behind it, and
  it makes the first PR a monster.
- **B — standalone module, incrementally** *(chosen)*: `backend/nitomatch/sports/futnet/`
  with its own application, routes and frontend screens, exactly like football and the
  goalkeeper; shared primitives imported from `nitobad` where they are already shared
  infrastructure (`device`, `encoders`, detectors, job queue), and sport-specific code
  written fresh. Per the owner's rule in issue #33 — *"a sport never imports another
  sport's code"* — calibration is **copied and adapted from the volleyball module**
  (`sports/volleyball/court.py` court-as-data + `lens.py` lens-fit with distortion), not
  imported from it and not taken from badminton's 4-corner path. Small, reviewable PRs;
  if the maintainers later lift the fit into `nitomatch/core`, futnet's pieces move with it.
- **C — extend `nitobad` with a futnet mode**: *rejected*: `nitobad` is slated to become
  `sports/badminton`; a second sport inside it is exactly what the architecture doc argues
  against, and it would not survive review.

## 7. How it works, per increment

### Increment 1 — socle (calibration, tracking, top view)

Backend `backend/nitomatch/sports/futnet/`:

- `court.py` — `FutnetCourt` **as data** (volleyball pattern): named floor points
  (corners, net-line ends, service-line ends), named lines (baselines, sidelines, net
  line, service band), net 3D reference (tape at 1.10 m); one instance per format
  (12.8×6, 12.8×9, 18×9); a `clearance` margin used by the tracker and the "in play"
  tests.
- `calibrate.py` — **lens-fit path copied from `sports/volleyball/`** (issue #33 rule:
  a sport never imports another sport's code): the user clicks any subset of the court's
  named points (at least four that pin the camera), optionally clicks along the net tape
  for the focal length; `lens.py` (copied, adapted) fits focal length + lens distortion +
  floor homography — this is what makes calibration survive a near corner being outside
  the picture on phone footage, and keeps accuracy in the clearance zone. Writes
  `calib.json` in the session folder; a check picture like football's. Calibration is
  per camera setup; when the court format changes between sets (§5.2) the same clicks
  can be re-used if the camera did not move, but each set keeps its own court instance.
- `detect.py` — reuses the shared pose detectors (YOLO11-pose / RF-DETR) through
  `nitobad.detectors`; ground point from the ankles via the fitted camera; jump filter
  kept but retuned (futnet has few jumps, high leg lifts).
- `track.py` — fixed slots per side (1–3), Hungarian assignment (court distance + shirt
  colour), forward/backward passes from an init frame, whole-video Viterbi pass to fix
  partner swaps; players allowed anywhere in court + clearance.
- `topview.py` — the 2D top view: court drawn from above (per the current set's format),
  players as dots in team colours with names, oriented with the camera side at the bottom
  (pattern of football's `minimap.py`); positions stored per frame in metres.
- `app.py` / `api.py` — sessions (one video, one match made of several sets), job queue
  (one analysis at a time, cancellable), routes `/api/futnet/...` mounted by the shared
  server.
- `exchange.py` — bundles, reusing `nitomatch/exchange.py`.
- Session file `session.json` (goalkeeper pattern): video, camera calibration, team
  colours and players, and the **set list** — each set carries its format
  (`double`/`triple`), court size, players-per-side, score target/margin, and (later)
  its boundary marks. Results: `match.json` (schema
  `schema/futnet.match.schema.json`) with per-set trajectories and stats.

Frontend `frontend/src/futnet/`: new-session wizard (video, set sequence — e.g. the
owner's double/triple alternation with target 11 up to 15 — teams), calibration page
(named points over the frame, like football's/volleyball's), video page with the **live
top view** beside it, results. Entry added to `frontend/src/lib/sports.ts`
(`status: 'available'`, route `/futnet`), texts in `src/i18n/futnet.{fr,en}.ts`.

Tests (no GPU): court geometry per format, lens-fit round-trip on synthetic points
(adapted from `tests/volleyball`/`tests/football` calibration tests), tracker assignment
on synthetic tracks, slot limits and per-set court switching.

### Increment 2 — heatmaps per set

- Set boundaries: **manual marks** on the timeline in the UI first (stored in the session
  file); the stats engine then slices trajectories per set.
- Per-player heatmap: presence histogram on a 0.5 m grid over court + clearance
  (pattern of `nitobad/analysis.py` `heatmap2d`), normalised, stored per set in
  `match.json`; rendered as a colour overlay on the top view and exportable (PNG).
- Zones (front/mid/back relative to the net) recomputed for futnet depths.

### Increment 3 — ball

- Ball detection: YOLO ball detection (football pattern) or TrackNetV3 tennis weights
  (TrackNet was first built for tennis); decision left to the plan after a spike on the
  owner's video.
- Touches/bounces from ball trajectory + player proximity and the FFF rules (3 touches /
  2, one bounce for men, fault conditions); ball trail on the top view.

### Increment 4 — rules and score

- Event rules from §5.1 (touches, faults, rally end), serve detection (server behind the
  baseline, cross-court on even/odd in singles competition), score state machine with a
  configurable target/margin per set (owner's format: 11, margin 2 up to 15; presets for
  the FFF formats 15→21 and 11→15 ×2 sets); set boundaries then derived automatically,
  manual marks kept as corrections.
- Corrections and "unknown" outcomes follow the goalkeeper pattern: the owner confirms
  with one click/key; nothing is invented silently.

## 8. What is left to the builder

- Exact reuse boundary for each primitive beyond calibration (decided: copied from
  volleyball per #33): import from `nitobad` where it is already shared infrastructure;
  fresh code where futnet's geometry/rules differ. Keep each PR small.
- Top view rendering split (backend OpenCV for the exported video vs frontend canvas for
  the live view) — both share the court model; decide in the implementation plan.
- Heatmap grid resolution and zone thresholds for futnet courts (recalibrated on the
  owner's videos, following `docs/development.md`: measured, not felt).
- Validation protocol on the owner's videos (positions/speeds plausible, top view aligned
  with the court, heatmaps matching a watched match).

## 9. Validation

The owner has futnet videos filmed with a fixed camera, on **both courts** (12.8 × 9 m
for the double sets, 18 × 9 m for the triple sets), in the alternating double/triple
format of §5.2. Each increment is checked on those videos before the PR: increment 1 on
positions and the top view (both court formats), increment 2 against a watched match,
increments 3–4 against the watched rallies and the score sheet.