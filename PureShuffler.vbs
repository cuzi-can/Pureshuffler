' Builds Pure Shuffler if needed and starts it, with no terminal window.
' Double-click this file, or point a shortcut at it. Keep it in the project
' folder (next to Cargo.toml): it finds everything else from there.
Option Explicit

Dim shell, files, projectDir, logFile, exeFile, exitCode

Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")

projectDir = files.GetParentFolderName(WScript.ScriptFullName)
logFile = files.BuildPath(projectDir, "build_log.txt")
exeFile = files.BuildPath(projectDir, "target\release\pureshuffler.exe")

If Not files.FileExists(files.BuildPath(projectDir, "Cargo.toml")) Then
    MsgBox "Cargo.toml was not found in:" & vbCrLf & projectDir & vbCrLf & vbCrLf & _
        "Keep this file in the Pure Shuffler project folder and use a shortcut to start it from elsewhere.", _
        vbExclamation, "Pure Shuffler"
    WScript.Quit 1
End If

shell.CurrentDirectory = projectDir

' Build first (hidden, and wait for it) so a failed build can be reported.
exitCode = shell.Run("cmd /c cargo build --release > build_log.txt 2>&1", 0, True)

If exitCode <> 0 Then
    MsgBox "The build failed. If Pure Shuffler is still open, close it and try again." & vbCrLf & vbCrLf & _
        "The details are in:" & vbCrLf & logFile, vbExclamation, "Pure Shuffler"
    WScript.Quit 1
End If

' Start the program itself, so no hidden cargo stays running next to it.
shell.Run """" & exeFile & """", 1, False
