' OpenDub.vbs — silent, portable Windows launcher (no console window).
' Resolution: active versioned runtime (runtime\active.txt -> runtime\runtimes\<id>\python),
' previous versioned runtime (rollback), legacy bundled runtime\python -> .venv -> OPENDUB_PYTHONW ->
' standard Python installs (3.12/3.13/3.14/3.11, per-user, SystemDrive and Program Files) ->
' pyw.exe/py.exe -3.12 -> pythonw.exe on PATH (WindowsApps Store stubs skipped).
' Shows setup instructions if no real Python is found.
Option Explicit
Dim sh, fso, dir, script, py, args, envPy, errNum, errDesc, rtId

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
script = dir & "\opendub.pyw"
py = ""
args = ""

rtId = ReadPointer(fso, dir & "\runtime\active.txt")
If rtId <> "" Then
    If fso.FileExists(dir & "\runtime\runtimes\" & rtId & "\python\pythonw.exe") Then
        py = dir & "\runtime\runtimes\" & rtId & "\python\pythonw.exe"
    End If
End If
If py = "" Then
    rtId = ReadPointer(fso, dir & "\runtime\previous.txt")
    If rtId <> "" Then
        If fso.FileExists(dir & "\runtime\runtimes\" & rtId & "\python\pythonw.exe") Then
            py = dir & "\runtime\runtimes\" & rtId & "\python\pythonw.exe"
        End If
    End If
End If
If py = "" Then
    If fso.FileExists(dir & "\runtime\python\pythonw.exe") Then
        py = dir & "\runtime\python\pythonw.exe"
    End If
End If
If py = "" Then
    If fso.FileExists(dir & "\.venv\Scripts\pythonw.exe") Then
        py = dir & "\.venv\Scripts\pythonw.exe"
    End If
End If

If py = "" Then
    envPy = sh.ExpandEnvironmentStrings("%OPENDUB_PYTHONW%")
    If envPy <> "%OPENDUB_PYTHONW%" And envPy <> "" Then
        If fso.FileExists(envPy) And Not IsStoreStub(envPy) Then py = envPy
    End If
End If

If py = "" Then py = FindStandardPython(fso, sh)

If py = "" Then
    py = FindLauncher(fso, sh, "pyw.exe")
    If py <> "" Then args = "-3.12 "
End If
If py = "" Then
    py = FindLauncher(fso, sh, "py.exe")
    If py <> "" Then args = "-3.12 "
End If

If py = "" Then
    py = FindInPath(fso, sh, "pythonw.exe")
End If

If sh.ExpandEnvironmentStrings("%OPENDUB_LAUNCHER_DRY_RUN%") = "1" Then
    If InStr(1, WScript.FullName, "cscript", vbTextCompare) > 0 Then
        WScript.Echo "LAUNCHER_DRY_RUN pythonw=" & py
        WScript.Echo "LAUNCHER_DRY_RUN args=" & Trim(args)
        WScript.Echo "LAUNCHER_DRY_RUN script=" & script
    End If
    If py = "" Then WScript.Quit 2
    WScript.Quit 0
End If

If py = "" Then
    MsgBox "OpenDub needs 64-bit Python 3.12 with Tk, but no usable Python was found." & vbCrLf & vbCrLf & _
           "Install Python 3.12 from:" & vbCrLf & _
           "  https://www.python.org/downloads/windows/" & vbCrLf & _
           "Choose the 64-bit installer and tick ""Add python.exe to PATH"" if offered." & vbCrLf & vbCrLf & _
           "Then double-click OpenDub.vbs again. If Windows still cannot find Python, create a local environment:" & vbCrLf & _
           "  py -3.12 -m venv """ & dir & "\.venv""" & vbCrLf & _
           "  """ & dir & "\.venv\Scripts\python.exe"" -m pip install -r """ & dir & "\requirements.txt""", vbExclamation, "OpenDub — Python not found"
    WScript.Quit 1
End If

On Error Resume Next
sh.Run """" & py & """ " & args & """" & script & """", 0, False
If Err.Number <> 0 Then
    errNum = Err.Number
    errDesc = Err.Description
    On Error GoTo 0
    MsgBox "Could not start OpenDub with:" & vbCrLf & "  " & py & vbCrLf & vbCrLf & _
           "Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/, then try again." & vbCrLf & _
           "(Error " & errNum & ": " & errDesc & ")", vbCritical, "OpenDub — launch failed"
    WScript.Quit 1
End If

Function IsStoreStub(path)
    IsStoreStub = (InStr(1, LCase(path), "windowsapps", vbTextCompare) > 0)
End Function

Function ReadPointer(fso, path)
    Dim ts, line
    ReadPointer = ""
    If Not fso.FileExists(path) Then Exit Function
    On Error Resume Next
    Set ts = fso.OpenTextFile(path, 1, False)
    If Err.Number = 0 Then
        If Not ts.AtEndOfStream Then line = Trim(ts.ReadLine())
        ts.Close
    End If
    Err.Clear
    On Error GoTo 0
    ReadPointer = line
End Function

Function FindStandardPython(fso, sh)
    Dim roots, rootIdx, vers, vi, suffix, basePath, candidate, sysDrive
    FindStandardPython = ""
    sysDrive = sh.ExpandEnvironmentStrings("%SystemDrive%")
    If sysDrive = "%SystemDrive%" Or sysDrive = "" Then sysDrive = "C:"
    vers = Array("312", "313", "314", "311")
    suffix = Array("", "-64")

    ' Per-user installs (%LOCALAPPDATA%\Programs\Python\Python312 etc.)
    For vi = LBound(vers) To UBound(vers)
        For Each suffix In Array("", "-64")
            candidate = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Programs\Python") & "\Python" & vers(vi) & suffix & "\pythonw.exe"
            If fso.FileExists(candidate) Then
                FindStandardPython = candidate
                Exit Function
            End If
        Next
    Next

    ' Legacy/current %SystemDrive%\Python3xx installs
    For vi = LBound(vers) To UBound(vers)
        For Each suffix In Array("", "-64")
            candidate = sysDrive & "\Python" & vers(vi) & suffix & "\pythonw.exe"
            If fso.FileExists(candidate) Then
                FindStandardPython = candidate
                Exit Function
            End If
        Next
    Next

    ' Program Files installs: %ProgramFiles%\Python312, %ProgramFiles%\Python\Python312, etc.
    For vi = LBound(vers) To UBound(vers)
        roots = Array(sh.ExpandEnvironmentStrings("%ProgramFiles%"), _
                      sh.ExpandEnvironmentStrings("%ProgramFiles%\Python"))
        For Each rootIdx In roots
            For Each suffix In Array("", "-64")
                candidate = rootIdx & "\Python" & vers(vi) & suffix & "\pythonw.exe"
                If fso.FileExists(candidate) Then
                    FindStandardPython = candidate
                    Exit Function
                End If
            Next
        Next
    Next

    ' Catch any other Python3* folder in standard roots.
    roots = Array(sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Programs\Python"), _
                  sh.ExpandEnvironmentStrings("%ProgramFiles%"), _
                  sysDrive)
    For Each rootIdx In roots
        If fso.FolderExists(rootIdx) Then
            For Each basePath In fso.GetFolder(rootIdx).SubFolders
                If LCase(Left(basePath.Name, 7)) = "python3" Then
                    candidate = basePath.Path & "\pythonw.exe"
                    If fso.FileExists(candidate) Then
                        FindStandardPython = candidate
                        Exit Function
                    End If
                End If
            Next
        End If
    Next
End Function

Function FindLauncher(fso, sh, exeName)
    Dim candidate, parts, part
    FindLauncher = ""
    candidate = sh.ExpandEnvironmentStrings("%SystemRoot%\" & exeName)
    If fso.FileExists(candidate) Then
        FindLauncher = candidate
        Exit Function
    End If
    candidate = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Programs\Python\Launcher\" & exeName)
    If fso.FileExists(candidate) Then
        FindLauncher = candidate
        Exit Function
    End If
    parts = Split(sh.ExpandEnvironmentStrings("%PATH%"), ";")
    For Each part In parts
        part = Trim(Replace(part, """", ""))
        If part <> "" And Not IsStoreStub(part) Then
            candidate = fso.BuildPath(part, exeName)
            If fso.FileExists(candidate) Then
                FindLauncher = candidate
                Exit Function
            End If
        End If
    Next
End Function

Function FindInPath(fso, sh, exeName)
    Dim pathVar, parts, part, candidate
    FindInPath = ""
    pathVar = sh.ExpandEnvironmentStrings("%PATH%")
    parts = Split(pathVar, ";")
    For Each part In parts
        part = Trim(Replace(part, """", ""))
        If part <> "" And Not IsStoreStub(part) Then
            candidate = fso.BuildPath(part, exeName)
            If fso.FileExists(candidate) Then
                FindInPath = candidate
                Exit Function
            End If
        End If
    Next
End Function
