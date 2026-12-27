# quay-dem: filming at night

"Quay đêm" is Vietnamese for night filming. A list of takes is written in the afternoon; the runner films it between 22:00 and 04:20 and leaves a
summary for the morning (in Vietnamese). `PY` is ComfyUI's own Python, see the README of the repository.

| File | What |
|---|---|
| `dem.py` | The runner: starts ComfyUI, films the scenes one by one, gives the card back |
| `kiem.py` | The check at 04:40: does the same way back when the runner is dead, hangs or still films |
| `chung.py` | What both share: settings, state file, processes, the way back, the summary |
| `viec\YYYY-MM-DD.json` | The list of one night, named after the evening (form: `examples\night.json`) |
| `duyet.json` | Your permission, night by night (form: `examples\duyet.json`). Without it the runner touches nothing |
| `nhat-ky\YYYY-MM-DD\` | What happened: `tom-tat.md` (summary), `results.jsonl`, `nhat-ky.log` |
| `thu\` | Tests with stand-ins; `kiem_comfy.py` is ComfyUI's own check of a list |

## The list

`args` is the argument line of `tools\video.py` without the name, with forward slashes. The order is the priority: at 04:20 no new scene begins, the rest is
simply not filmed. The take of film 1, scene hello, try 1 is called `p1-hello-t1-small_00001_.mp4`.

- Kind `small`: a take. Kind `hd`: a finished take sharpened with SeedVR2 (`tools\upscale.py`); its `args` begin with the clip, which may come from an earlier line of the
  same list. More than 125 pictures need `--overlap 2`. Kind `sharp`: H3's own second pass (`--refine`), which redraws the picture.
- `"still": "sp-name.png"` saves the last picture of the take in ComfyUI's input folder; a later line may begin from it (`--image sp-name.png`). If that take
  failed, the lines that need it are skipped. On an `hd` line it may name the picture and the part:
  `{"name": "sp-name.png", "frame": 0, "crop": [x0, y0, x1, y1], "size": [736, 1280]}`.

Before the first night: make the folder `quay-dem\viec`, copy `examples\night.json` there as `YYYY-MM-DD.json` and `examples\duyet.json` to `quay-dem\duyet.json`, and
put your own dates in. Stop ComfyUI before 22:00 (`comfyui.ps1 stop`): the runner starts its own and does not begin beside another one.

Check a list by day, first the list, then every graph with ComfyUI's own check (on the processor, about 20 s):

```powershell
PY quay-dem\dem.py --check --night 2027-01-15
```

```powershell
PY quay-dem\thu\kiem_comfy.py quay-dem\viec\2027-01-15.json
```

## Another AI on the same card

If a language model normally holds the card, fill in `engine` in `config.json`. The runner stops it, films, starts it again and asks it one question.

| Key | What |
|---|---|
| `start`, `stop` | commands as lists, like `["pwsh", "-File", "C:/ai/engine.ps1", "start"]` |
| `marks` | words that are all in the command line of its process |
| `names` | its program names, like `["python.exe"]` |
| `card_names` | programs that hold the card as long as they exist; ComfyUI is not started before they are gone |
| `health_url` | an address that answers `{"loaded": true}` when it is ready |
| `ask` | a command that puts one question to it; the question is added at the end (`QUESTION` and `ANSWER` in `chung.py`) |

`stranger_programs` names programs that are never ended: the evening waits up to 2 h for them. With empty lists the runner only films. Keys you leave out stay empty.

## Rules it keeps

- The whole list is proved before anything is stopped. One fault and the night does not begin.
- A small take is cancelled after 8 min, an hd one after 15, a sharp one after 20; past 124 pictures the limit grows as pictures ** 1.7.
- Only the hung job is cancelled. If it does not let go of the card within 45 s, the runner's own ComfyUI is started again.
- Three failures in a row, or the engine coming back by itself, end the night.
- Processes are ended only by their number and time of birth: those the runner wrote down, or a ComfyUI that its own start command just made. A foreign ComfyUI is never ended.
- The engine is only ever started, never restarted: if it runs but does not answer, the summary says so.
- A second start in the same night goes on with the scenes that are not filmed yet.
- Exit codes: 0 all well, 1 the engine does not answer, 2 nothing begun, 3 all well but no scene was filmed.

## Two scheduled tasks

Run this in the folder of the repository. The tasks run while you are signed in; the check catches up a missed start, the runner does not.

```powershell
$dir = (Get-Location).Path
$py = "$dir\comfyui\app\ComfyUI_windows_portable\python_embeded\python.exe"     # or where your ComfyUI is
$who = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
$common = @{ AllowStartIfOnBatteries = $true; DontStopIfGoingOnBatteries = $true; WakeToRun = $true; ExecutionTimeLimit = [TimeSpan]::Zero }
Register-ScheduledTask -TaskName 'H3-Night' -Principal $who -Settings (New-ScheduledTaskSettingsSet @common) `
    -Trigger (New-ScheduledTaskTrigger -Daily -At '22:00') `
    -Action (New-ScheduledTaskAction -Execute $py -Argument "-X utf8 quay-dem\dem.py" -WorkingDirectory $dir)
Register-ScheduledTask -TaskName 'H3-Check' -Principal $who -Settings (New-ScheduledTaskSettingsSet @common -StartWhenAvailable) `
    -Trigger (New-ScheduledTaskTrigger -Daily -At '04:40') `
    -Action (New-ScheduledTaskAction -Execute $py -Argument "-X utf8 quay-dem\kiem.py" -WorkingDirectory $dir)
```

To take them away: `Unregister-ScheduledTask -TaskName 'H3-Night','H3-Check' -Confirm:$false`

## Tests

No card, no real port, no real command. The first takes 4 to 7 minutes.

```powershell
PY quay-dem\thu\test_dem.py
```

```powershell
PY quay-dem\thu\test_no_engine.py
```
