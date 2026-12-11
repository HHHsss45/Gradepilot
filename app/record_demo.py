"""Record a silent demo video of the web app (for the presentation), with captions.
Needs the app running (default http://localhost:8502), `pip install playwright imageio-ffmpeg`, and Google Chrome.
Usage: python app/record_demo.py [url]  -> app_out/demo/GradePilot_demo.mp4
Makes one real run in app_out/ (grade and rank, 3 TA scores typed, rest filled with rater 1). No API calls."""
import shutil, subprocess, sys
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8502"
OUT = Path(__file__).resolve().parent.parent / "app_out/demo"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1280, 800

CAP_JS = """t => {
  let d = document.getElementById('demo-cap');
  if (!d) { d = document.createElement('div'); d.id = 'demo-cap';
    d.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:1000px;z-index:99999;' +
      'background:rgba(25,25,25,.88);color:#fff;font:500 21px/1.35 -apple-system,Helvetica,sans-serif;padding:12px 22px;border-radius:10px;text-align:center';
    document.body.appendChild(d); }
  d.style.display = t ? 'block' : 'none'; d.textContent = t; }"""


def run(p):
    br = p.chromium.launch(channel="chrome", headless=True)
    ctx = br.new_context(viewport={"width": W, "height": H}, record_video_dir=str(OUT), record_video_size={"width": W, "height": H})
    pg = ctx.new_page()

    def idle(ms=600):
        pg.wait_for_timeout(300)
        try:
            pg.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"] img, [data-testid=\"stStatusWidgetRunningIcon\"]')", timeout=30000)
        except Exception:
            pass
        pg.wait_for_timeout(ms)

    def cap(text, ms=0):
        pg.evaluate(CAP_JS, text)
        if ms: pg.wait_for_timeout(ms)

    def scroll(dy, steps=6):
        pg.mouse.move(800, 400)
        for _ in range(steps):
            pg.mouse.wheel(0, dy / steps); pg.wait_for_timeout(120)

    def go(screen):
        pg.get_by_test_id("stSidebar").get_by_text(screen, exact=True).click(); idle(900)

    pg.goto(URL); pg.get_by_text("1. Start a grading batch").wait_for(timeout=60000); idle(800)
    cap("GradePilot: a cheap AI grades every short answer; the TA reads only the answers most likely to be wrong.", 4500)
    cap("1 · Start: pick a batch (1,535 Mohler answers), the cheap AI grader, and the TA budget (10%).", 4000)
    pg.get_by_role("button", name="Grade and rank").click(); idle(1200)
    cap("Every answer gets an AI score and P(AI score is correct). No API calls in the demo: scores were computed earlier.", 3500)
    scroll(500)
    cap("The TA queue takes the lowest P first: the 154 answers left of the red line.", 4500)

    go("2. Review queue")
    cap("2 · Review queue: the most doubtful answer first. Question, reference answer, student answer.", 4500)
    tog = pg.get_by_role("switch", name="Show the AI score to the TA")
    tog.set_checked(False, force=True); idle(1200)
    cap("The AI score can be hidden, so the TA is not pulled toward it (anchoring).", 3500)
    tog.set_checked(True, force=True); idle(1200)
    cap("Or shown, with P(correct) and the AI's rationale. The TA types a score and saves.", 3000)
    for s in ["3", "1", "4"]:
        box = pg.get_by_placeholder("type a score")
        box.click(); box.type(s, delay=180); box.press("Tab"); idle(500)
        pg.get_by_role("button", name="Save ▶").click(); idle(1300)
    cap("For the demo, the rest of the queue is filled with the dataset's human scores (as in the project's simulation).", 3000)
    pg.get_by_text("Demo shortcut").click(); idle(500)
    pg.get_by_role("button", name="Fill the rest with rater 1").click(); idle(1200)

    go("3. Report")
    cap("3 · Report: 154 scores from the TA, the rest from the AI. Agreement with the human grader goes up vs AI only.", 5000)
    scroll(450)
    cap("Answers where the TA changed the AI score a lot go to a consensus queue; final scores download as CSV.", 4500)

    go("4. Results")
    cap("4 · Results: reading the doubtful answers first beats reading random answers, at every TA budget.", 6000)
    scroll(500)
    cap("Project headline (from the report): guarantee mode on three datasets.", 4000)

    go("5. TA study")
    cap("5 · TA study: a real person grades the review queue, AI score hidden for half; the app logs score and time.", 5000)
    cap("Result (1 person, 40 answers): 36 s per answer, and a lean toward the AI score when shown (not significant).", 5500)
    cap("", 500)
    vid = pg.video.path()
    ctx.close(); br.close()
    return Path(vid)


with sync_playwright() as p:
    webm = run(p)
mp4 = OUT / "GradePilot_demo.mp4"
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "22", "-movflags", "+faststart", str(mp4)], check=True)
shutil.move(str(webm), str(OUT / "GradePilot_demo_raw.webm"))
print(f"-> {mp4}")
