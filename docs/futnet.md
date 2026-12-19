# Futnet

Players and ball followed on a match filmed by one still camera: singles, doubles or triples.

In the app (`/futnet`): choose or send a video, mark at least four points of the floor on one of its
pictures, start the analysis, then watch the video with the players, the ball and the contacts drawn
over it, beside the court seen from above.

Not there yet: cutting the match into rallies, the score, player names and statistics beyond where each
player went. Contacts are not checked against hand labels, and the numbers of two team-mates may swap.

## Where things are

`<data>/futnet/videos/` holds the videos sent from the browser; those of `<data>/videos/` and of
`NITOMATCH_VIDEOS` are used where they are. Each match has its folder in `<data>/futnet/matches/`:
its setup, the court's marks, `results.json`, the players detected (`detections.pkl`, read back when
analysed again) and the log. They hold pictures and places of real people: keep them out of the repository.

## Command line

```bash
cd backend
.venv/bin/python -m nitomatch.sports.futnet.analyse VIDEO --calibration FILE.json --out FOLDER [--overlay]
```

The routes are under `/api/futnet` (`backend/nitomatch/sports/futnet/api.py`). Without a graphics card a
7-minute match takes a little over two hours.
