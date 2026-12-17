from contextlib import asynccontextmanager
from pathlib import Path

import plotly
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api import router
from src.data import ROOT
from src.records import initialize
from src.workflow import recover_interrupted_tasks

FRONTEND = ROOT / "frontend"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时确保任务记录库存在。"""
    initialize()
    recover_interrupted_tasks()
    yield


app = FastAPI(title="无线信号分析工作台", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=FRONTEND), name="frontend")


@app.get("/", include_in_schema=False)
def workbench():
    return FileResponse(FRONTEND / "index.html")


@app.get("/vendor/plotly.min.js", include_in_schema=False)
def plotly_asset():
    """随当前 Plotly 环境提供浏览器资源，无需 CDN 或构建工具。"""
    return FileResponse(PLOTLY_JS, media_type="application/javascript",
                        headers={"Cache-Control": "public, max-age=3600"})

