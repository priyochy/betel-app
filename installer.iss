[Setup]
AppId={{B37D891A-9F7B-4A55-ABCD-2C3E67A81021}
AppName=Betel Leaf Infection Detector
AppVersion=1.0.0
AppPublisher=Priyo
DefaultDirName={autopf}\Betel Leaf Infection Detector
DefaultGroupName=Betel Leaf Infection Detector
OutputDir=Output
OutputBaseFilename=BetelLeafDetector-Setup
ArchitecturesInstallIn64BitMode=x64
ArchitecturesAllowed=x64
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\BetelLeafDetector.exe

[Files]
Source: "dist\BetelLeafDetector\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Betel Leaf Infection Detector"; Filename: "{app}\BetelLeafDetector.exe"
Name: "{autodesktop}\Betel Leaf Infection Detector"; Filename: "{app}\BetelLeafDetector.exe"

[Run]
Filename: "{app}\BetelLeafDetector.exe"; Description: "Launch Betel Leaf Infection Detector"; Flags: postinstall nowait skipifsilent
