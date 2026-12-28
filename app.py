"""Live Subtitles & Translation ('Ondertitels') - Orchestration Entry Point.

Coordinates FastAPI web server, WebSocket broadcasting, Zeroconf mDNS,
and the modular core transcription and translation engines.
"""

import asyncio
import base64
import json
import multiprocessing
import os
import signal
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import List

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from core import (
    AudioStream,
    TranscriptionEngine,
    load_environment,
    resource_path,
)
from core.glossary import extract_text_from_pdf_bytes, parse_glossary_terms

# Initialize environment configuration
load_environment()

app = FastAPI(title="Ondertitels Live Subtitles")


class ConnectionManager:
    """Manages active WebSocket client connections and broadcasting."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict) -> None:
        dead_connections = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                dead_connections.append(connection)

        for dead in dead_connections:
            try:
                self.active_connections.remove(dead)
            except ValueError:
                pass


manager = ConnectionManager()
engine = TranscriptionEngine(manager.broadcast)


# ============================================================================
# FastAPI Lifespan Events
# ============================================================================
@app.on_event("startup")
async def startup_event():
    print("--- NEW APP VERSION STARTED (Async Arch) ---")
    asyncio.create_task(engine.run())

    active_port = int(os.getenv("ACTIVE_PORT", "8000"))

    # Zeroconf (mDNS) Broadcast
    def start_zeroconf():
        try:
            from zeroconf import ServiceInfo, Zeroconf

            time.sleep(1)

            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(('10.255.255.255', 1))
                local_ip = s.getsockname()[0]
            except Exception:
                local_ip = '127.0.0.1'
            finally:
                s.close()

            info = ServiceInfo(
                "_http._tcp.local.",
                "Ondertitels._http._tcp.local.",
                addresses=[socket.inet_aton(local_ip)],
                port=active_port,
                properties={'path': '/live'},
                server="ondertitels.local.",
            )

            app.state.zeroconf = Zeroconf()
            try:
                app.state.zeroconf.register_service(info, allow_name_change=True)
            except Exception as z_err:
                print(f"Notice: Zeroconf registration skipped or name collision: {z_err}")
            app.state.zeroconf_info = info

            mac_name = socket.gethostname()
            if not mac_name.endswith('.local'):
                mac_name += '.local'

            print("\n" + "=" * 60)
            print("🌍 LIVE VIEWER IS READY! Verbinden vanaf telefoon/tablet:")
            print("=" * 60)
            if active_port == 80:
                print("1. http://ondertitels.local/live   (Directe naam via Zeroconf)")
                print(f"2. http://{mac_name}/live       (Apple Bonjour / Native)")
                print(f"3. http://{local_ip}/live            (Direct IP - Als namen niet werken)")
            else:
                print(f"1. http://ondertitels.local:{active_port}/live   (Directe naam via Zeroconf)")
                print(f"2. http://{mac_name}:{active_port}/live       (Apple Bonjour / Native)")
                print(f"3. http://{local_ip}:{active_port}/live            (Direct IP - Als namen niet werken)")
            print("=" * 60 + "\n")

        except Exception as e:
            import traceback
            err_msg = traceback.format_exc()
            print(f"Zeroconf setup failed:\n{err_msg}")

    threading.Thread(target=start_zeroconf, daemon=True).start()

    def open_browser():
        target_url = f"http://127.0.0.1:{active_port}"
        for _ in range(120):
            try:
                with urllib.request.urlopen(target_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.5)
        webbrowser.open(target_url)

    threading.Thread(target=open_browser, daemon=True).start()


@app.on_event("shutdown")
async def shutdown_event():
    try:
        if hasattr(app.state, 'zeroconf'):
            app.state.zeroconf.unregister_service(app.state.zeroconf_info)
            app.state.zeroconf.close()
            print("Zeroconf service unregistered.")
    except Exception:
        pass

    try:
        if hasattr(engine, "stop"):
            await engine.stop()
        elif hasattr(engine.stt_engine, "stop_runpod_pod"):
            await engine.stt_engine.stop_runpod_pod()
    except Exception as e:
        print(f"[Shutdown] Notice: could not stop engine/pod: {e}")

    try:
        engine.audio_stream.stop(terminate_pyaudio=True)
    except Exception:
        pass


# ============================================================================
# HTTP & WebSocket Endpoints
# ============================================================================
@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open(resource_path("templates/index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.get("/live", response_class=HTMLResponse)
@app.get("/live/", response_class=HTMLResponse)
@app.get("/viewer", response_class=HTMLResponse)
async def get_viewer():
    try:
        path = resource_path("templates/viewer.html")
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return HTMLResponse(content=f"Error loading viewer.html: {e}", status_code=500)


@app.get("/telemetry", response_class=HTMLResponse)
@app.get("/telemetry/", response_class=HTMLResponse)
async def get_telemetry():
    try:
        path = resource_path("templates/telemetry.html")
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return HTMLResponse(content=f"Error loading telemetry.html: {e}", status_code=500)


@app.get("/api/liturgy/status")
async def get_liturgy_status():
    return engine.get_liturgy_status()


@app.post("/api/liturgy/upload")
async def upload_liturgy(request: Request):
    """Accept a KerkBeamer PDF (multipart or base64 JSON) or plain liturgy text and activate dynamic glossary."""
    content_type = (request.headers.get("content-type") or "").lower()
    liturgy_text = ""
    filename = ""

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload_file = form.get("file")
            if upload_file is not None and hasattr(upload_file, "read"):
                filename = getattr(upload_file, "filename", "") or "liturgie.pdf"
                raw_bytes = await upload_file.read()
                if filename.lower().endswith(".pdf") or raw_bytes[:4] == b"%PDF":
                    liturgy_text = extract_text_from_pdf_bytes(raw_bytes)
                else:
                    liturgy_text = raw_bytes.decode("utf-8", errors="replace")
            if not liturgy_text and form.get("liturgy_text"):
                liturgy_text = str(form.get("liturgy_text"))
        else:
            body = await request.json()
            filename = str(body.get("filename") or "")
            if body.get("pdf_base64"):
                raw_bytes = base64.b64decode(body["pdf_base64"])
                liturgy_text = extract_text_from_pdf_bytes(raw_bytes)
            elif body.get("liturgy_text"):
                liturgy_text = str(body.get("liturgy_text"))
    except RuntimeError as e:
        return JSONResponse(status_code=503, content={"status": "error", "error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "error": f"Kon liturgie niet lezen: {e}"})

    if not liturgy_text.strip():
        return JSONResponse(status_code=400, content={"status": "error", "error": "Geen tekst gevonden in PDF of liturgie-invoer."})

    status = await engine.process_liturgy(liturgy_text, filename=filename)
    return {"status": "ok", **status}


@app.post("/api/liturgy/terms")
async def update_liturgy_terms(request: Request):
    """Manually update or clear the active dynamic liturgy glossary terms."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Ongeldige JSON-invoer."})

    if body.get("clear"):
        status = engine.clear_extra_glossary_terms()
        return {"status": "ok", **status}

    if isinstance(body.get("terms"), list):
        terms = [str(t).strip() for t in body["terms"] if str(t).strip()]
    else:
        terms = parse_glossary_terms(str(body.get("terms_text") or ""))

    status = engine.set_extra_glossary_terms(terms, source="manual", pending_pod=False)
    return {"status": "ok", **status}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_json({
            "action": "init_config",
            "enable_trans_3": getattr(engine, 'enable_trans_3', True),
            "enable_trans_4": getattr(engine, 'enable_trans_4', False),
            "back_trans_source": getattr(engine, 'back_trans_source', 'trans1'),
            "source_lang": engine.source_lang,
            "target_lang_1": engine.target_lang_1,
            "target_lang_2": engine.target_lang_2,
            "target_lang_3": engine.target_lang_3,
            "target_lang_4": engine.target_lang_4,
            "device_index": engine.audio_stream.current_device_index
        })
        if hasattr(engine, "get_telemetry_snapshot"):
            await websocket.send_json(engine.get_telemetry_snapshot())
        if hasattr(engine, "get_liturgy_status"):
            await websocket.send_json(engine.get_liturgy_status())
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("action") == "update_config":
                    engine.update_config(msg)
                    await manager.broadcast({
                        "action": "init_config",
                        "enable_trans_3": getattr(engine, 'enable_trans_3', True),
                        "enable_trans_4": getattr(engine, 'enable_trans_4', False),
                        "back_trans_source": getattr(engine, 'back_trans_source', 'trans1'),
                        "source_lang": engine.source_lang,
                        "target_lang_1": engine.target_lang_1,
                        "target_lang_2": engine.target_lang_2,
                        "target_lang_3": engine.target_lang_3,
                        "target_lang_4": engine.target_lang_4,
                        "device_index": getattr(engine.audio_stream, 'current_device_index', None)
                    })
                elif msg.get("action") == "get_devices":
                    devices = engine.get_input_devices()
                    await websocket.send_json({"action": "device_list", "devices": devices})
                elif msg.get("action") == "get_telemetry":
                    if hasattr(engine, "get_telemetry_snapshot"):
                        await websocket.send_json(engine.get_telemetry_snapshot())
                elif msg.get("action") == "shutdown":
                    print("Shutdown requested from UI")
                    engine.is_paused = True
                    engine.restart_required = True
                    try:
                        if hasattr(engine, "stop"):
                            await engine.stop()
                        elif hasattr(engine.stt_engine, "stop_runpod_pod"):
                            await engine.stt_engine.stop_runpod_pod()
                    except Exception as e:
                        print(f"[Shutdown] Notice: could not stop engine/pod: {e}")

                    try:
                        await websocket.send_json({"action": "server_stopped"})
                    except Exception:
                        pass

                    def force_exit():
                        time.sleep(1.5)
                        print("Forcing exit...")
                        os._exit(0)

                    threading.Thread(target=force_exit, daemon=True).start()
                    if sys.platform != "win32":
                        os.kill(os.getpid(), signal.SIGINT)
            except Exception as e:
                print(f"WS Handling Error: {e}")
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ============================================================================
# Application Entry Point
# ============================================================================
if __name__ == "__main__":
    import uvicorn

    multiprocessing.freeze_support()

    ACTIVE_PORT = 8000
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(('0.0.0.0', 80))
        s.close()
        ACTIVE_PORT = 80
    except OSError:
        print("Poort 80 vereist beheerdersrechten (sudo). Terugvallen op poort 8000.")

    os.environ["ACTIVE_PORT"] = str(ACTIVE_PORT)
    print(f"Starting server on http://0.0.0.0:{ACTIVE_PORT}")
    uvicorn.run(app, host="0.0.0.0", port=ACTIVE_PORT)
