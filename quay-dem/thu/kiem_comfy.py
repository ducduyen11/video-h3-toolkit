r"""ComfyUI's own check of a night's list, on the processor, without a server and without the card: a wrong node, option or file name shows by day.

    PY quay-dem\thu\kiem_comfy.py quay-dem\viec\NIGHT.json

dem.py --check proves the list (options, files, names); this proves the graphs that ComfyUI will get. Pictures that the same night makes first are
replaced by one that exists. About 20 s, most of it for loading ComfyUI's nodes. Ends with an error when one line is refused.
"""
import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "tools"))
import h3config                                                         # noqa: E402

COMFY, IN, OUT = h3config.COMFY, h3config.INPUT, h3config.OUTPUT


def main():
    path = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]
    import chung
    import dem
    cfg = chung.real()
    jobs, bad = dem.read_jobs(path, cfg.inputs, cfg.outputs)
    for m in ("video", "upscale", "sheet", "utils", "h3config"):                     # our names must not hide ComfyUI's
        sys.modules.pop(m, None)
    sys.path[:] = [str(COMFY)] + [p for p in sys.path if Path(p) not in (HERE, HERE.parent / "tools")]
    sys.argv = ["main.py", "--cpu", "--disable-api-nodes", "--input-directory", str(IN), "--output-directory", str(OUT)]
    import comfy.options
    comfy.options.enable_args_parsing()
    import execution
    import folder_paths
    import nodes
    from utils.extra_config import load_extra_path_config
    folder_paths.set_input_directory(str(IN))
    folder_paths.set_output_directory(str(OUT))
    for paths in (COMFY / "extra_model_paths.yaml", h3config.ROOT / "models.yaml"):       # the second is written by comfyui.ps1
        if paths.is_file():
            load_extra_path_config(str(paths))
    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))
    IN.mkdir(parents=True, exist_ok=True)
    stand_ins = {kind: next(IN.glob(f"*.{kind}"), IN / f"h3-check.{kind}") for kind in ("png", "mp4")}
    ours = [p for p in stand_ins.values() if not p.exists()]              # nothing there yet: ComfyUI only asks whether the file exists
    for p in ours:
        p.touch()
    wrong = list(bad)
    for job in jobs:
        graph = job["graph"]
        for node in graph.values():
            key = {"LoadImage": "image", "LoadVideo": "file"}.get(node["class_type"])
            if key and not (IN / str(node["inputs"][key])).is_file():
                node["inputs"][key] = stand_ins["png" if key == "image" else "mp4"].name
        ok = asyncio.run(execution.validate_prompt(job["name"], graph, None))
        if not ok[0] or ok[3]:
            wrong.append(f"{job['name']}: {ok[1]} {ok[3]}")
    for p in ours:
        p.unlink()
    print(f"{path.name}: {len(jobs)} lines, " + ("all accepted by ComfyUI" if not wrong else f"{len(wrong)} REFUSED"))
    for w in wrong:
        print("  ", str(w)[:900])
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
