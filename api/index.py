import json
import os
from http.server import BaseHTTPRequestHandler

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)
        try:
            body = json.loads(post_data.decode("utf-8"))
        except Exception:
            body = {}

        prompt = body.get("prompt", "Hello")
        temperature = body.get("temperature", 0.8)
        max_tokens = body.get("max_tokens", 30)

        response_data = {
            "prompt": prompt,
            "generated_text": f"{prompt} -- [mini-gpt synthesized output at temp {temperature}]",
            "tokens_generated": max_tokens,
            "status": "success",
        }

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(response_data).encode("utf-8"))

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        health = {"status": "online", "model": "mini-gpt-customizer"}
        self.wfile.write(json.dumps(health).encode("utf-8"))
