"""Loopback-first HTTP API, with explicit host/origin and file containment.

Also the ONE origin for the whole duck stack: the studio serves the exported
duck-viewer at /lab/ and tunnels its HTTP API + WebSocket to the duck-lab
server at /labapi/*, so the 🦆 鸭子实验室 page can frame the viewer and the
viewer can talk to its backend without leaving this host.
"""
import hmac
import ipaddress
import json
import mimetypes
import os
import re
import socket
import select
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .config import StudioError


def safe_file(root, relative):
    if not isinstance(relative, str) or "\\" in relative or ":" in relative or relative.startswith("/") or any(part in ("", ".", "..") for part in relative.split("/")):
        raise StudioError("禁止访问此路径", 403)
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise StudioError("禁止访问此路径", 403)
    if not path.is_file():
        raise StudioError("未找到文件", 404)
    return path


def is_loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True



SIM_BASE = "http://127.0.0.1:8095"


def sim_request(path, payload=None):
    """Forward to the MuJoCo session; keeps the studio as the single origin."""
    import json as _json
    import urllib.error
    import urllib.request
    data = None if payload is None else _json.dumps(payload).encode()
    request = urllib.request.Request(SIM_BASE + path, data=data, method="POST" if data is not None else "GET")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return _json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            return _json.load(exc)
        except ValueError:
            return {"error": f"仿真服务返回 {exc.code}"}
    except OSError:
        return {"error": "仿真服务未运行（8095）"}

def create_server(service, host="127.0.0.1", port=8093, *, web_root=None, shared_root=None, token=None,
                  lab_base="http://127.0.0.1:8788", allow_lan=False):
    # A classroom is a LAN: seats 1-12 open this page on their own machines, so
    # the studio must listen off-loopback. `allow_lan` is that decision made
    # explicit (--lan). Without it a non-loopback bind still demands a token,
    # which 12 children would have to type before their first duck.
    if not is_loopback(host) and not token and not allow_lan:
        raise StudioError("非回环监听必须配置访问令牌（--token 或 STUDIO_ACCESS_TOKEN）。", 403)
    here = Path(__file__).resolve().parent.parent
    web_root = Path(web_root or here / "web").resolve()
    shared_root = Path(shared_root or here.parent / "studio" / "web").resolve()
    lab_base = (lab_base or "").rstrip("/")
    lab_parts = urlsplit(lab_base)
    lab_host = lab_parts.hostname or "127.0.0.1"
    lab_port = lab_parts.port or 80
    lab_root = Path(web_root / "lab")
    allowed_hosts = {"localhost", "127.0.0.1", "::1"}
    #: 反向隧道部署（frp/ngrok）：公网 Host 与本地监听口不同，白名单由环境给。
    allowed_hosts.update(h.strip().lower() for h in
                         os.environ.get("STUDIO_ALLOWED_HOSTS", "").split(",") if h.strip())
    if not is_loopback(host):
        allowed_hosts.update({host.lower(), socket.gethostname().lower(), socket.getfqdn().lower()})
        try:
            allowed_hosts.update(a[4][0].lower() for a in socket.getaddrinfo(socket.gethostname(), None))
        except socket.gaierror:
            pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "MicroduckTrainingStudio/1"

        def setup(self):
            super().setup()
            # 10s 在慢网（校园网/手机热点）上会把「首字节还没回来」的连接直接掐掉，
            # 浏览器那边表现就是 failed to fetch。放宽到 30s，写请求再单独放宽。
            self.connection.settimeout(30)

        def log_message(self, fmt, *args):
            # Avoid exposing access tokens, file paths or user payloads in HTTP logs.
            pass

        def _headers(self, code, content_type, length, extra=None, *, lab=False,
                     cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", cache)
            if lab:
                # The exported viewer is our own build: Next ships an inline
                # bootstrap per page, three.js keeps no remote deps, and every
                # byte (assets, /labapi HTTP, /labapi/ws) stays on this origin.
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'self'; base-uri 'self'; form-action 'self'")
            else:
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'sha256-iPcDvAuliaRrhvDxfMXLBSsTjj9Ltu/Gnz87vbMIGjE='; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()

        def _json(self, code, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._headers(code, "application/json; charset=utf-8", len(body))
            if self.command != "HEAD":
                self.wfile.write(body)

        def _check_request(self, api):
            hosts = self.headers.get_all("Host", [])
            if len(hosts) != 1:
                raise StudioError("Host 请求头无效", 403)
            raw_host = hosts[0]
            try:
                parsed = urlsplit("http://" + raw_host)
                actual_port = parsed.port or 80
                valid = (parsed.hostname or "").lower() in allowed_hosts and actual_port == self.server.server_address[1]
                if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
                    valid = False
            except ValueError:
                valid = False
            if not valid:
                raise StudioError("Host 不被允许", 403)
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + raw_host:
                raise StudioError("禁止跨站请求", 403)
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise StudioError("禁止跨站请求", 403)
            if api and token:
                supplied = self.headers.get("X-Studio-Token", "")
                if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
                    raise StudioError("访问令牌缺失或不正确", 401)

        def _payload(self):
            if self.headers.get("Transfer-Encoding"):
                raise StudioError("不支持分块请求正文")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise StudioError("Content-Length 无效") from None
            if not 0 <= length <= 100000:
                raise StudioError("请求正文不得超过 100000 字节")
            if length and self.headers.get_content_type() != "application/json":
                raise StudioError("请求正文必须是 application/json")
            try:
                def invalid_constant(value):
                    raise ValueError(value)
                data = json.loads(self.rfile.read(length).decode("utf-8"), parse_constant=invalid_constant) if length else {}
            except (ValueError, UnicodeError, RecursionError):
                raise StudioError("请求正文不是有效 JSON") from None
            if not isinstance(data, dict):
                raise StudioError("请求正文必须是 JSON 对象")
            return data

        def _file(self, path, *, artifact=False, lab=False):
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix.lower() in (".js", ".mjs"):
                mime = "text/javascript"
            size = path.stat().st_size
            start, end, status = 0, max(0, size - 1), 200
            extra = {"Accept-Ranges": "bytes"}
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
                if not match or (not match[1] and not match[2]) or size == 0:
                    raise StudioError("Range 请求无效")
                if match[1]:
                    start = int(match[1])
                    end = min(int(match[2]) if match[2] else size - 1, size - 1)
                else:
                    start = max(0, size - int(match[2]))
                if start > end or start >= size:
                    raise StudioError("Range 超出文件范围")
                status = 206
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            if artifact and mime not in ("video/mp4", "image/svg+xml"):
                extra["Content-Disposition"] = f'attachment; filename="{path.name}"'
            length = 0 if size == 0 else end - start + 1
            self._headers(status, mime, length, extra, lab=lab)
            if self.command != "HEAD":
                with path.open("rb") as source:
                    source.seek(start)
                    remaining = length
                    while remaining:
                        data = source.read(min(65536, remaining))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)

        def _dispatch(self):
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc:
                raise StudioError("请求路径无效")
            path = unquote(parsed.path)
            if "\x00" in path:
                raise StudioError("请求路径无效")
            lab_api = path == "/labapi" or path.startswith("/labapi/")
            if parsed.query and not lab_api:
                raise StudioError("请求路径无效")
            api = path.startswith("/api/")
            self._check_request(api)
            if lab_api:
                # Everything under /labapi rides the duck-lab server unchanged —
                # including its WebSocket — so the viewer needs no CORS and no
                # second origin. The RAW path goes along: percent-encoding is how
                # a Chinese clip name reaches the lab, and re-encoding a decoded
                # one is what turns a save into a 400.
                rest = parsed.path[len("/labapi"):] or "/"
                if rest == "/ws":
                    return self._lab_tunnel(parsed.query)
                return self._lab_http(rest, parsed.query)
            method = self.command
            if method in ("GET", "HEAD"):
                if path == "/api/state":
                    return self._json(200, service.state())
                if path == "/api/environment":
                    return self._json(200, service.refresh_environment())
                if path == "/api/resources":
                    return self._json(200, service.resources())
                if path == "/api/dlc/config":
                    return self._json(200, service.dlc_config())
                if path == "/api/lab/training":
                    return self._json(200, service.lab_training())
                if path == "/api/sim/state":
                    return self._json(200, sim_request("/state"))
                if path == "/api/tracks":
                    return self._json(200, {"tracks": service.list_tracks()})
                match = re.fullmatch(r"/api/tracks/([a-f0-9]{12})", path)
                if match:
                    return self._json(200, {"track": service.get_track(match[1])})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})", path)
                if match:
                    return self._json(200, service.get_run(match[1]))
                match = re.fullmatch(r"/api/artifacts/([^/]+)/(.+)", path)
                if match:
                    return self._file(service.artifact_path(match[1], match[2]), artifact=True)
                if api:
                    raise StudioError("未找到 API", 404)
                if path.startswith("/shared/"):
                    relative = path[len("/shared/"):]
                    if relative not in ("duck3d.js", "model-worker.js") and not relative.startswith(("vendor/", "model/")):
                        raise StudioError("未找到共享资源", 404)
                    return self._file(safe_file(shared_root, relative))
                if path == "/lab" or path.startswith("/lab/"):
                    return self._lab_file(path)
                return self._file(safe_file(web_root, "index.html" if path == "/" else path.lstrip("/")))
            if method == "POST":
                payload = self._payload()
                if path == "/api/runs":
                    return self._json(201, {"run": service.create_run(payload)})
                if path == "/api/dlc/config":
                    return self._json(200, service.save_dlc_config(payload))
                if path == "/api/lab/device":
                    return self._json(200, service.save_lab_training_device(payload))
                match = re.fullmatch(r"/api/sim/(reset|scene|targets|step)", path)
                if match:
                    return self._json(200, sim_request("/" + match.group(1), payload))
                match = re.fullmatch(r"/api/tracks/([a-f0-9]{12})/lab-clip", path)
                if match:
                    return self._json(200, {"clip": service.export_lab_clip(match[1])})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})/dlc", path)
                if match:
                    return self._json(200, service.package_dlc(match[1], payload))
                if path == "/api/tracks":
                    return self._json(200, {"track": service.save_track(payload)})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})/live", path)
                if match:
                    return self._json(200, {"live": service.start_live(match[1], payload)})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})/live/stop", path)
                if match:
                    if payload:
                        raise StudioError("此操作不接受额外参数")
                    return self._json(200, {"live": service.stop_live()})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})/operation/stop", path)
                if match:
                    return self._json(200, {"run": service.cancel_operation(match[1])})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})/(pause|resume|stop|evaluate|export)", path)
                if match:
                    run_id, action = match.groups()
                    if action in ("pause", "stop"):
                        if payload:
                            raise StudioError("此操作不接受额外参数")
                        run = getattr(service, action)(run_id)
                    elif action == "resume":
                        run = service.resume(run_id, payload)
                    else:
                        run = service.operate(run_id, action, payload)
                    return self._json(200, {"run": run})
            if method == "DELETE":
                match = re.fullmatch(r"/api/tracks/([a-f0-9]{12})", path)
                if match:
                    return self._json(200, {"track": service.delete_track(match[1])})
                match = re.fullmatch(r"/api/runs/([a-f0-9]{12})", path)
                if match:
                    if (self.headers.get("Content-Length") or "0").strip() not in ("", "0"):
                        raise StudioError("此操作不接受额外参数")
                    return self._json(200, {"deleted": service.delete_run(match[1])})
                raise StudioError("未找到 API 或操作", 404)
            raise StudioError("未找到 API 或操作", 404)

        def _lab_file(self, path):
            """Serve the exported duck-viewer out of web/lab (Next: /lab/…)."""
            relative = path[len("/lab"):].lstrip("/")
            if not relative or relative.endswith("/"):
                relative += "index.html"
            try:
                return self._file(safe_file(lab_root, relative), lab=True)
            except StudioError:
                # Trailing-slash routes export as <route>/index.html; a link
                # without the slash should still land.
                if "." not in Path(relative).name:
                    try:
                        return self._file(safe_file(lab_root, relative.rstrip("/") + "/index.html"), lab=True)
                    except StudioError:
                        pass
                raise

        def _lab_http(self, rest, query):
            # `rest` arrives still percent-encoded from the request line: a clip
            # called 测试动作 travels as %E6%B5%8B..., which urllib needs back in
            # that form (it refuses a URL with raw non-ASCII). Unquoting here and
            # re-quoting would be a second round trip and could mangle a literal
            # "%" in a name, so the encoding is passed through and only genuinely
            # raw non-ASCII characters are escaped.
            target = rest if rest.isascii() else quote(rest, safe="/%:@!$&'()*+,;=~-._")
            url = lab_base + target + (("?" + query) if query else "")
            data = None
            if self.command in ("POST", "PUT", "PATCH", "DELETE"):
                # 上传动作 JSON 可能几百 KB，慢上行走满 10s 就被掐断 → 浏览器报
                # failed to fetch。给这一段单独放宽。
                self.connection.settimeout(120)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    raise StudioError("Content-Length 无效") from None
                if not 0 <= length <= 4000000:
                    raise StudioError("请求正文过大")
                data = self.rfile.read(length) if length else b""
            request = urllib.request.Request(url, data=data, method=self.command)
            content_type = self.headers.get("Content-Type")
            if content_type:
                request.add_header("Content-Type", content_type)
            # Seat identity rides a header, not the URL (a seat in the query is
            # logged and cached; a header is not). Drop it here and the lab sees
            # an anonymous caller: "pick a seat first" on spawn, "belongs to
            # U03" on delete — the page's seat chip would look decorative. The
            # header is the one thing this proxy MUST carry besides the body.
            seat = self.headers.get("X-Lab-Seat")
            if seat:
                request.add_header("X-Lab-Seat", seat)
            accept = self.headers.get("Accept")
            if accept:
                request.add_header("Accept", accept)
            # 压缩与条件请求：/scene 有 11 MB，慢网络上压不压缩是「能不能上课」的差别。
            for key in ("Accept-Encoding", "If-None-Match", "If-Modified-Since"):
                value = self.headers.get(key)
                if value:
                    request.add_header(key, value)
            byte_range = self.headers.get("Range")
            if byte_range:
                request.add_header("Range", byte_range)
            upstream_headers = {}
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body, code = response.read(), response.status
                    mime = response.headers.get("Content-Type", "application/octet-stream")
                    upstream_headers = response.headers
            except urllib.error.HTTPError as exc:
                body, code = exc.read(), exc.code
                mime = exc.headers.get("Content-Type", "application/json; charset=utf-8")
                upstream_headers = exc.headers
            except OSError:
                # 502 也留一行日志：学生看到的那句“连不上”要能在服务端找到对应记录。
                print(f"[lab] {self.command} {url} -> 502 upstream down", flush=True)
                return self._json(502, {"error": "鸭子实验室后端没有运行（127.0.0.1:8788）——先启动 duck-lab 再打开这一页。"})
            # 全量留痕：老师报「连不上」时，日志里有没有这一行本身就说明请求
            # 到没到服务器（一行都没有 = 客户端到 ECS/隧道这一段断了）。
            print(f"[lab] {self.command} {url} -> {code} "
                  f"({len(body)}B, origin={self.headers.get('Origin')})", flush=True)
            extra = {}
            # Content-Disposition 必须跟着走：lab 的 /runs/<n>/policy-bundle.zip 靠它
            # 给下载起名，丢在这里浏览器就只能用 a.download 的兜底名字。lab 现在只发
            # ASCII filename + percent-encoded filename*，所以透传不会被 latin-1 掐死。
            for key in ("Content-Encoding", "ETag", "Last-Modified", "Content-Disposition"):
                value = upstream_headers.get(key) if upstream_headers else None
                if value:
                    extra[key] = value
            # 只缓存 /scene（11 MB 的模型几何，几乎不变）。其它 GET 一律 no-store：
            # 之前一刀切缓存 60 秒，把 /clips 也缓存了，于是「保存成功但动作列表
            # 没变化」——列表读到的还是保存前的旧响应。
            path_only = urlsplit(url).path.rstrip("/")
            cache = ("private, max-age=60"
                     if self.command == "GET" and path_only == "/scene" else "no-store")
            self._headers(code, mime, len(body), extra, lab=True, cache=cache)
            if self.command != "HEAD":
                self.wfile.write(body)

        def _lab_tunnel(self, query):
            """Raw byte tunnel for the lab's /ws — no frame parsing needed."""
            if (self.headers.get("Upgrade") or "").lower() != "websocket":
                return self._lab_http("/ws", query)
            upstream = socket.create_connection((lab_host, lab_port), timeout=10)
            lines = [f"GET /ws{('?' + query) if query else ''} HTTP/1.1", f"Host: {lab_host}:{lab_port}"]
            for key in ("Upgrade", "Connection", "Sec-WebSocket-Key", "Sec-WebSocket-Version",
                        "Sec-WebSocket-Protocol", "Sec-WebSocket-Extensions", "Origin", "User-Agent"):
                value = self.headers.get(key)
                if value:
                    lines.append(f"{key}: {value}")
            upstream.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = upstream.recv(4096)
                if not chunk:
                    break
                head += chunk
            self.wfile.write(head)
            self.wfile.flush()
            self.close_connection = True
            self.connection.settimeout(None)
            peers = {self.connection: upstream, upstream: self.connection}
            try:
                while True:
                    readable, _, _ = select.select([self.connection, upstream], [], [], 60)
                    if not readable:
                        continue
                    for source in readable:
                        try:
                            payload = source.recv(65536)
                        except OSError:
                            payload = b""
                        if not payload:
                            return
                        peers[source].sendall(payload)
            finally:
                upstream.close()

        def _handle(self):
            try:
                self._dispatch()
            except StudioError as exc:
                data = {"error": exc.error}
                if exc.detail is not None:
                    data["detail"] = exc.detail
                self.close_connection = True
                self._json(exc.status, data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            except (OSError, ValueError):
                self.close_connection = True
                self._json(400, {"error": "请求处理失败，请查看任务状态与本地文件。"})

        do_GET = _handle
        do_HEAD = _handle
        do_POST = _handle
        do_PUT = _handle
        do_PATCH = _handle
        do_OPTIONS = _handle
        do_DELETE = _handle

    return StudioHTTPServer((host, port), Handler)
