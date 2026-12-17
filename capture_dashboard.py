import pyautogui as pg
import time
import ctypes
from pathlib import Path
from datetime import datetime

ROOT = Path(r"D:\SEMESTER 3\SPS\EAS")
OUTPUT = ROOT / "DASHBOARD"

pg.FAILSAFE = True
pg.PAUSE = 0.35

WIDTH, HEIGHT = pg.size()

PAGES = [
    ("01_Overview", 190),
    ("02_Dataset_Explorer", 241),
    ("03_Signal_Processing", 293),
    ("04_System_Identification", 345),
    ("05_Gas_Estimation", 396),
    ("06_Continuous_PINN", 448),
    ("07_Sensor_Drift", 500),
    ("08_Validation", 552),
]

records = []

def point(x, y):
    return (
        round(x * WIDTH / 1670),
        round(y * HEIGHT / 896)
    )

def click(x, y):
    pg.click(*point(x, y))

def top():
    pg.moveTo(*point(1600, 700))
    pg.scroll(100)
    time.sleep(1.5)

def capture(folder, name):
    directory = OUTPUT / folder
    directory.mkdir(parents=True, exist_ok=True)

    pg.moveTo(*point(275, 100))
    time.sleep(3)

    path = directory / f"{name}.png"
    pg.screenshot().save(path)

    records.append(path)
    print(f"[SAVED] {path.relative_to(OUTPUT)}")

def scroll_capture(folder, prefix, count=2):
    for i in range(count):
        pg.moveTo(*point(1600, 700))
        pg.scroll(-5)
        time.sleep(2)
        capture(folder, f"{prefix}_{i+1:02d}")

def maximize():
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(512)

    ctypes.windll.user32.GetWindowTextW(
        hwnd, title, 512
    )

    if "mox" not in title.value.lower():
        raise RuntimeError(
            "MOX Analytics bukan window aktif."
        )

    ctypes.windll.user32.ShowWindow(hwnd, 3)
    time.sleep(2)

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("MOX ANALYTICS - DOCUMENTATION CAPTURE")
    print(f"Resolution: {WIDTH} x {HEIGHT}")
    print("=" * 50)

    print("Pindah ke MOX Analytics dalam 10 detik.")
    print("Jangan gunakan mouse selama proses.")
    print("Arahkan mouse ke pojok kiri atas untuk STOP.")

    time.sleep(10)
    maximize()

    for folder, y in PAGES:
        print(f"\n[PAGE] {folder}")

        click(125, y)
        time.sleep(4)
        top()

        capture(folder, "01_Main_View")

        scroll_capture(
            folder,
            "02_Analysis_Detail",
            count=2
        )

        top()

        if folder not in [
            "01_Overview",
            "02_Dataset_Explorer",
            "08_Validation"
        ]:
            for tab, x in [
                ("Figures", 435),
                ("Tables", 520),
                ("Metrics", 600)
            ]:
                click(x, 247)
                time.sleep(4)

                capture(folder, f"03_{tab}")
                scroll_capture(
                    folder,
                    f"04_{tab}_Detail",
                    count=1
                )

                top()

    index = [
        "# MOX Analytics Dashboard",
        "",
        "Dashboard documentation for EAS SPS.",
        "",
        f"Captured: {datetime.now():%Y-%m-%d %H:%M}",
        f"Resolution: {WIDTH} x {HEIGHT}",
        "",
    ]

    for folder, _ in PAGES:
        index.append(
            f"## {folder[3:].replace('_', ' ')}"
        )
        index.append("")

        for path in sorted((OUTPUT / folder).glob("*.png")):
            relative = path.relative_to(OUTPUT).as_posix()

            index.append(
                f"### {path.stem.replace('_', ' ')}"
            )
            index.append(f"![Dashboard]({relative})")
            index.append("")

    (OUTPUT / "README.md").write_text(
        "\n".join(index),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print(f"FINISHED: {len(records)} screenshots")
    print(f"Output: {OUTPUT}")
    print("=" * 50)

if __name__ == "__main__":
    main()