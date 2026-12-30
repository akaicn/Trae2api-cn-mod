@echo off
rem Trae2api-cn tray launcher (no window).
rem A .bat double-click always flashes a cmd console briefly; it hands off to
rem the tray VBS (hidden) and exits immediately, so no window stays open.
rem launch.vbs belongs to the legacy one-click launcher, so skip it here.
for %%F in ("%~dp0*.vbs") do (
  if /i not "%%~nxF"=="launch.vbs" (
    wscript //nologo "%%~fF"
    goto :end
  )
)
:end
