# Betel Leaf Infection Detector — Windows desktop build

This package adds a Windows desktop wrapper and a GitHub Actions workflow to build the existing Flask + TensorFlow + scikit-learn project.

## Build the Windows application

1. Push this folder's contents to your GitHub repository (including `.github/workflows/windows-build.yml`).
2. Open the repository's **Actions** tab.
3. Select **Build Windows EXE** → **Run workflow**.
4. Wait for the Windows build to finish.
5. Open the completed run and download the `BetelLeafDetector-Windows-x64` artifact.

The artifact contains:
- `BetelLeafDetector-Setup.exe` — Windows installer.
- `BetelLeafDetector-Portable-Windows-x64.zip` — portable application folder. Extract it and run `BetelLeafDetector.exe`.

## Important runtime notes

- This application includes the model files already present in `models/`.
- `gate.py` uses `openai/clip-vit-base-patch32`. That CLIP model is **not present in the supplied repository ZIP**. On first launch, the app attempts to download it from Hugging Face; internet access is therefore required on first launch. Later launches can use the local Hugging Face cache.
- The app uses TensorFlow CPU, PyTorch, OpenCV and other large native dependencies. The resulting build is expected to be large and first startup can take several minutes.
- Windows WebView2 runtime is required by pywebview. Most supported Windows 10/11 systems already have it; install Microsoft's WebView2 Runtime if the desktop window cannot open.
- The original model files and prediction logic have not been retrained or altered.

## Files added

- `desktop.py`: starts Flask locally and displays it in a native desktop window.
- `requirements-windows.txt`: Windows build dependencies, including the original code's missing `scikit-image` runtime dependency.
- `BetelLeafDetector.spec`: PyInstaller packaging configuration.
- `installer.iss`: Inno Setup installer definition.
- `.github/workflows/windows-build.yml`: builds Windows artifacts on GitHub-hosted Windows runners.

A Windows executable has not been built inside this Linux environment. The GitHub Actions workflow performs that Windows-specific build.
