import importlib

TASKS = ("remove", "add_replace", "enhance", "restore", "change_color", "formatting", "open_ended")

EDITORS: dict[str, str] = {
    "lama": ".models.lama:Lama",
    "migan": ".models.migan:MIGAN",
    "rorem": ".models.rorem:RORem",
    "objectclear": ".models.objectclear:ObjectClear",
    "osor": ".models.osor:OSOR",
    "sdxl-inpaint": ".models.sdxl_inpaint:SDXLInpaint",
    "paint-by-inpaint": ".models.instruct_add:PaintByInpaint",
    "erasedraw": ".models.instruct_add:EraseDraw",
    "realesrgan": ".models.realesrgan:RealESRGAN",
    "hvi-cidnet": ".models.hvi_cidnet:HVICIDNet",
    "instructir": ".models.instructir:InstructIR",
    "vosr": ".models.vosr:VOSR",
    "codeformer": ".models.codeformer:CodeFormer",
    "gfpgan": ".models.gfpgan:GFPGAN",
    "ddcolor": ".models.ddcolor:DDColor",
    "ben2": ".models.ben2:BEN2",
    "birefnet": ".models.birefnet:BiRefNet",
    "sdxl-outpaint": ".models.sdxl_inpaint:SDXLOutpaint",
    "plain-code": ".models.plain_code:PlainCode",
    "instruct-pix2pix": ".models.instruct_add:InstructPix2Pix",
    "magicbrush": ".models.instruct_add:MagicBrush",
    "realedit": ".models.instruct_add:RealEdit",
    "flux2-klein-4b": ".models.flux2_klein:Flux2Klein4B",
}


def get_editor(name: str):
    target = EDITORS.get(name)
    if target is None:
        raise SystemExit(f"no editor {name!r}; registered: {sorted(EDITORS)}")
    module, class_name = target.split(":")
    return getattr(importlib.import_module(module, __name__), class_name)()


def editors_of(task: str) -> list[str]:
    return [name for name in EDITORS if task in get_editor(name).tasks]
