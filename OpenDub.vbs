' OpenDub.vbs — silent Windows launcher (no console window / no cmd flash).
' Prefers .venv\Scripts\pythonw.exe, then the local Miniconda pythonw, then pythonw on PATH.
Option Explicit
Dim sh, fso, dir, py, cmd
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
If fso.FileExists(dir & "\.venv\Scripts\pythonw.exe") Then
    py = dir & "\.venv\Scripts\pythonw.exe"
ElseIf fso.FileExists("D:\AI\miniconda3\pythonw.exe") Then
    py = "D:\AI\miniconda3\pythonw.exe"
Else
    py = "pythonw.exe"
End If
cmd = """" & py & """ """ & dir & "\opendub.pyw"""
sh.Run cmd, 0, False
