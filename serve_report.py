"""
Moltbook Intelligence Report Server
Serves the intelligence report UI with all analysis data
"""

import http.server
import socketserver
import json
import os
import webbrowser
from pathlib import Path

PORT = 8888
DIRECTORY = Path(__file__).parent


class MoltbookHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DIRECTORY), **kwargs)

    def do_GET(self):
        # Serve analysis manifest
        if self.path == "/api/manifest":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            analysis_dir = DIRECTORY / "pipeline_output" / "analysis"
            files = (
                list(analysis_dir.glob("analysis_*.json"))
                if analysis_dir.exists()
                else []
            )
            manifest = {"analysis_files": [f.name for f in files], "count": len(files)}
            self.wfile.write(json.dumps(manifest).encode())
            return

        # Serve individual analysis file
        if self.path.startswith("/api/analysis/"):
            filename = self.path.replace("/api/analysis/", "")
            filepath = DIRECTORY / "pipeline_output" / "analysis" / filename

            if filepath.exists() and filepath.suffix == ".json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                with open(filepath, "r", encoding="utf-8") as f:
                    self.wfile.write(f.read().encode())
                return
            else:
                self.send_error(404, "File not found")
                return

        # Serve aggregated results
        if self.path == "/api/results":
            filepath = DIRECTORY / "sentiment_analysis_results.json"
            if filepath.exists():
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                with open(filepath, "r", encoding="utf-8") as f:
                    self.wfile.write(f.read().encode())
                return
            else:
                self.send_error(404, "Results file not found")
                return

        # Serve AI insights
        if self.path == "/api/insights":
            filepath = DIRECTORY / "ai_insights.json"
            if filepath.exists():
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                with open(filepath, "r", encoding="utf-8") as f:
                    self.wfile.write(f.read().encode())
                return
            else:
                self.send_error(
                    404, "AI insights not found. Run generate_insights.py first."
                )
                return

        # Default handler
        return super().do_GET()

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


def main():
    print(
        f"""
╔══════════════════════════════════════════════════════════════════╗
║  🦞 MOLTBOOK INTELLIGENCE REPORT SERVER                          ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Starting server at: http://localhost:{PORT}                      ║
║                                                                  ║
║  API Endpoints:                                                  ║
║    GET /api/manifest  - List of analysis files                   ║
║    GET /api/results   - Aggregated analysis results              ║
║    GET /api/insights  - Pre-generated AI insights                ║
║    GET /api/analysis/<filename> - Individual analysis file       ║
║                                                                  ║
║  Open intelligence_report.html in your browser                   ║
║  Press Ctrl+C to stop the server                                 ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
    """
    )

    # Check if required files exist
    results_file = DIRECTORY / "sentiment_analysis_results.json"
    insights_file = DIRECTORY / "ai_insights.json"
    analysis_dir = DIRECTORY / "pipeline_output" / "analysis"

    if not results_file.exists():
        print("⚠️  Warning: sentiment_analysis_results.json not found!")
    else:
        print(f"✅ Found aggregated results")

    if not insights_file.exists():
        print("⚠️  Warning: ai_insights.json not found!")
        print("   Run 'python generate_insights.py' to create AI insights")
    else:
        print(f"✅ Found AI insights")

    if not analysis_dir.exists():
        print("⚠️  Warning: pipeline_output/analysis/ directory not found!")
    else:
        analysis_count = len(list(analysis_dir.glob("analysis_*.json")))
        print(f"✅ Found {analysis_count} individual analysis files")

    print()

    with socketserver.TCPServer(("", PORT), MoltbookHandler) as httpd:
        # Open browser automatically
        url = f"http://localhost:{PORT}/intelligence_report.html"
        print(f"🌐 Opening browser: {url}")
        webbrowser.open(url)

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n🛑 Server stopped.")


if __name__ == "__main__":
    main()
