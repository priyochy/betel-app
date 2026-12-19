# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, collect_submodules
import os

root = os.path.abspath(os.path.dirname(SPECPATH))
datas = [
    (os.path.join(root, "models"), "models"),
    (os.path.join(root, "templates"), "templates"),
    (os.path.join(root, "static"), "static"),
]
binaries = []
hiddenimports = []
for package in ["tensorflow", "keras", "torch", "transformers", "sklearn", "skimage", "cv2", "webview", "flask_compress"]:
    try:
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:
        print("Collection warning:", package, exc)

hiddenimports += collect_submodules("sklearn")
hiddenimports += collect_submodules("skimage")
hiddenimports += ["engineio.async_drivers.threading", "webview.platforms.edgechromium"]

a = Analysis(
    [os.path.join(root, "desktop.py")],
    pathex=[root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "IPython", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="BetelLeafDetector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False,
    upx=False,
    name="BetelLeafDetector",
)
