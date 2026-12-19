"""HTTP routes of the futnet application (FastAPI), served by the NitoMatch app under /api/futnet.

Thin: every route calls one method of `App` (app.py). What the application refuses becomes an HTTP error: 404
for what does not exist, 400 for what cannot be done, with the reason in `detail`, in the interface's language.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.routing import APIRoute

from .app import API, App, language, tr

Json = dict[str, Any]


class FutnetRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def handler(request: Request):
            language.set("fr" if request.headers.get("accept-language", "").startswith("fr") else "en")
            try:
                return await handle(request)
            except LookupError as error:
                raise HTTPException(404, str(error)) from None
            except (ValueError, RuntimeError) as error:
                raise HTTPException(400, str(error)) from None

        return handler


def build_router(app: App) -> APIRouter:
    """The routes of one futnet application (one data folder)."""
    router = APIRouter(prefix=API, route_class=FutnetRoute, tags=["futnet"])

    @router.get("/videos")
    def videos() -> list[Json]:
        return app.videos()

    @router.put("/upload", status_code=201)
    async def upload(request: Request, name: str = "video.mp4") -> Json:
        """A video sent from the browser, as the raw body of the request. Written under a temporary name, renamed
        when complete."""
        left = int(request.headers.get("content-length") or 0)
        target, part = app.upload_target(name, left)
        try:
            with part.open("wb") as out:
                async for chunk in request.stream():
                    await run_in_threadpool(out.write, chunk)
                    left -= len(chunk)
            if left > 0:
                raise ValueError(tr("the upload stopped before the end", "envoi interrompu avant la fin"))
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        return {"path": target.as_posix(), "name": target.name}

    @router.get("/matches")
    def matches() -> list[Json]:
        return app.matches()

    @router.post("/matches", status_code=201)
    def create(data: Json = Body(default_factory=dict)) -> Json:
        """A new match: {name, video, format, date}."""
        return {"id": app.create(data)}

    @router.get("/matches/{match}")
    def match_info(match: str) -> Json:
        return app.info(match)

    @router.delete("/matches/{match}")
    def remove(match: str) -> Json:
        app.remove(match)
        return {"ok": True}

    @router.get("/matches/{match}/frame")
    def frame(match: str, t: float = 0.0) -> Response:
        return Response(app.frame(match, t), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @router.get("/matches/{match}/video")
    def video(match: str) -> FileResponse:
        return FileResponse(app.safe_video(app.setup(match)["video"]))

    def marks_of(data: Json) -> tuple[dict, list]:
        marks, size = data.get("marks"), data.get("size")
        try:
            marks = {str(name): [float(x), float(y)] for name, (x, y) in marks.items()}
            size = [int(size[0]), int(size[1])]
        except (AttributeError, TypeError, ValueError, IndexError):
            raise ValueError("expected {marks: {name: [x, y]}, size: [width, height]}") from None
        if min(size) <= 0:
            raise ValueError("expected {marks: {name: [x, y]}, size: [width, height]}")
        return marks, size

    @router.post("/matches/{match}/fit")
    def fit(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.fit(match, *marks_of(data))

    @router.put("/matches/{match}/marks")
    def save_marks(match: str, data: Json = Body(default_factory=dict)) -> Json:
        return app.save_marks(match, *marks_of(data))

    @router.post("/matches/{match}/analyse")
    def analyse(match: str) -> Json:
        return app.analyse(match)

    @router.post("/matches/{match}/cancel")
    def cancel(match: str) -> Json:
        return app.cancel(match)

    @router.get("/matches/{match}/results")
    def results(match: str) -> FileResponse:
        return FileResponse(app.results_file(match), media_type="application/json")

    return router
