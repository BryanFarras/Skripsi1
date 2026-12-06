#!/usr/bin/env python3
"""
Captures high-resolution Retina (2x DPI) screenshots of the live AI Music Detector
web interfaces (`/` XAI Dashboard and `/visualizer` Spectrogram Analyzer) using
installed Google Chrome via Playwright, saving both .png and .pdf into `misc/thesis/figures/`.
"""

import sys
import time
import socket
import subprocess
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
FIGURES_DIR = PROJECT_ROOT / "misc" / "thesis" / "figures"
DEMO_AUDIO = PROJECT_ROOT / "backend" / "uploads" / "acestep_01_indie_pop.mp3"
FALLBACK_AUDIO = PROJECT_ROOT / "backend" / "uploads" / "sample_ai_test.wav"


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def save_png_and_pdf(png_path: Path):
    """Also saves a high-resolution PDF alongside the PNG for LaTeX/Tectonic."""
    pdf_path = png_path.with_suffix(".pdf")
    with Image.open(png_path) as img:
        rgb = img.convert("RGB")
        rgb.save(pdf_path, "PDF", resolution=300.0)
    return png_path, pdf_path


def main(host: str = "127.0.0.1", port: int = 8087):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = DEMO_AUDIO if DEMO_AUDIO.exists() else FALLBACK_AUDIO
    base_url = f"http://{host}:{port}"

    server_proc = None
    if not is_port_open(host, port):
        server_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", host, "--port", str(port)],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            if is_port_open(host, port):
                break
            time.sleep(0.5)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(
                viewport={"width": 1480, "height": 1080},
                device_scale_factor=2,
            )
            page = context.new_page()

            # ------------------------------------------------------------------
            # 1. Open XAI Dashboard (`/`) and wait for auto-loaded track analysis
            # ------------------------------------------------------------------
            print(f"[*] Navigating to {base_url}/ ...")
            page.goto(f"{base_url}/", wait_until="networkidle", timeout=60000)
            page.wait_for_function(
                """() => {
                    const ov = document.getElementById('loadingOverlay');
                    const rows = document.querySelectorAll('#featureList .feature-item-row');
                    return (!ov || ov.style.display === 'none') && rows.length > 0;
                }""",
                timeout=60000,
            )
            page.wait_for_timeout(500)

            # Screenshot 1: Top Upload / Active Track + 5s Forensic Slice Waveform
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
            s1_png = FIGURES_DIR / "fig_4_12_antarmuka_web_upload_waveform.png"
            page.locator(".xai-top-section").screenshot(path=str(s1_png))
            save_png_and_pdf(s1_png)
            print(f"[+] Saved Screenshot 1: {s1_png.name}")

            # Screenshot 2: Bottom XAI Dashboard in Expert Forensic Mode (K1)
            # Scroll cleanly to .xai-bottom-section top so viewport frames both columns neatly
            page.evaluate("document.querySelector('.xai-bottom-section').scrollIntoView({behavior: 'instant', block: 'start'})")
            page.wait_for_timeout(400)
            s2_png = FIGURES_DIR / "fig_4_13_antarmuka_web_xai_expert.png"
            page.screenshot(path=str(s2_png), full_page=False)
            save_png_and_pdf(s2_png)
            print(f"[+] Saved Screenshot 2: {s2_png.name}")

            # Screenshot 3: Bottom XAI Dashboard in Perceptual Layman Mode (K2)
            page.click("#modeBtnLayman")
            page.wait_for_timeout(400)
            page.evaluate("document.querySelector('.xai-bottom-section').scrollIntoView({behavior: 'instant', block: 'start'})")
            page.wait_for_timeout(300)
            s3_png = FIGURES_DIR / "fig_4_14_antarmuka_web_xai_layman.png"
            page.screenshot(path=str(s3_png), full_page=False)
            save_png_and_pdf(s3_png)
            print(f"[+] Saved Screenshot 3: {s3_png.name}")

            # ------------------------------------------------------------------
            # 4. Open Spectrogram Visualizer (`/visualizer`) & analyze track
            # ------------------------------------------------------------------
            print(f"[*] Navigating to {base_url}/visualizer ...")
            page.goto(f"{base_url}/visualizer", wait_until="networkidle", timeout=60000)
            page.set_input_files("#audioFileInput", str(audio_path))
            page.wait_for_function(
                """() => {
                    const ms = document.getElementById('mediaScreen');
                    return ms && ms.style.display !== 'none';
                }""",
                timeout=60000,
            )
            if page.locator("#btnSpecFull").is_visible():
                page.click("#btnSpecFull")
            page.wait_for_timeout(800)

            s4_png = FIGURES_DIR / "fig_4_15_antarmuka_web_visualizer.png"
            page.screenshot(path=str(s4_png), full_page=False)
            save_png_and_pdf(s4_png)
            print(f"[+] Saved Screenshot 4: {s4_png.name}")

            browser.close()
    finally:
        if server_proc is not None:
            server_proc.terminate()

    print("[OK] All 4 thesis web UI screenshots captured successfully!")


if __name__ == "__main__":
    main()
