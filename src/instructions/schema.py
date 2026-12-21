from dataclasses import asdict, dataclass, field

HUMOROUS = "humorous"

OPERATIONS = {
    "Add": "Inserting the subject into the image.",
    "Change-Color": "Color-correcting, silhouetting or otherwise changing the color of the subject, or colorizing "
                    "a black and white subject.",
    "Enhance": "Sharpen, enhance, blur/unblur, remove flash/glare/lens flares.",
    "Image-Formatting": "Change file type, vectorize, adjust dimensions, etc.: any change to image parameters that do "
                        "not affect the image content or aesthetics.",
    "Open-Ended": "The edit allows the editor to be creative, such as \"Edit this photo.\" or \"humorous\" or "
                  "\"do something funny with this photo\".",
    "Remove": "Erasing the subject from the image.",
    "Replace": "Substituting the subject with something specified in the instructions.",
    "Restore": "Fixing damages to the subject resulting from the preservation (e.g. stains, creases, faded color).",
    "Other": "Select this if you don't know what action is being performed.",
}

SUBJECTS = {
    "Animal": "One or multiple non-human animals.",
    "Background": "The background of the image.",
    "Body-Part": "The edit is not changing an entire person, but a body part.",
    "Clothing/Accessories": "Clothing items, accessories, leashes/collars/harnesses, anything wearable by humans or "
                            "animals.",
    "Drawing": "A hand-drawn drawing or handwritten note.",
    "Food": "Edible ingredients, prepared dishes, etc.",
    "Logo": "Logos or symbols.",
    "Manmade-Structure": "Buildings, furniture, other man-made structures or objects.",
    "Media": "Old photographs, screenshots, movie/game posters, memes, etc.: any form of print or digital media.",
    "Nature": "Plants, mountains, bodies of water, etc.: any naturally occurring items that are not people or animals.",
    "Person": "A person or group of people.",
    "Text/Patterns": "Text or patterns.",
    "Vehicle": "Cars, trucks, bikes, aircraft, trains, etc. any form of transportation vehicle.",
    "Other": "Select this if you don't know.",
}

ALIASES = {
    "change color": "Change-Color", "changecolor": "Change-Color", "color": "Change-Color",
    "formatting": "Image-Formatting", "image formatting": "Image-Formatting",
    "open ended": "Open-Ended", "openended": "Open-Ended",
    "clothing": "Clothing/Accessories", "accessories": "Clothing/Accessories", "apparel": "Clothing/Accessories",
    "body part": "Body-Part", "bodypart": "Body-Part",
    "text": "Text/Patterns", "patterns": "Text/Patterns",
    "manmade structure": "Manmade-Structure", "structure": "Manmade-Structure", "object": "Manmade-Structure",
    "people": "Person", "persons": "Person", "human": "Person", "humans": "Person", "face": "Body-Part",
    "hair": "Body-Part", "image": "Media", "photo": "Media", "picture": "Media",
}


OPERATION_WORDS = {
    "Change-Color": ["colorize", "colorise", "colorization", "colour", "color correct", "color correcting",
                     "recolor", "silhouette", "darken", "lighten", "change hair", "add color"],
    "Enhance": ["fix", "clean", "clean up", "cleanup", "touch up", "retouch", "sharpen", "blur", "unblur", "brighten",
                "adjust", "balance", "match", "reduce noise", "denoise", "smooth", "focus", "define", "un distort",
                "highlight", "reduce glow", "add brightness"],
    "Image-Formatting": ["vectorize", "digitize", "trace", "resize", "crop", "scale", "save", "center", "frame",
                         "rotate", "flip", "flip image", "convert", "separate"],
    "Add": ["insert", "extend"],
    "Remove": ["clear"],
    "Replace": ["change", "swap", "face swap", "alter", "translate", "change haircut", "change expression",
                "change style"],
    "Open-Ended": ["create", "draw", "drawn", "render", "cartoonify", "animate", "stylize", "mashup", "fill",
                   "modernize"],
    "Other": ["move", "combine", "merge", "blend", "duplicate", "mirror", "change size", "reduce size", "reduce",
              "change position", "change length", "lengthen", "censor", "modify", "keep"],
}
SUBJECT_WORDS = {
    "Clothing/Accessories": ["helmet", "glasses", "tie", "mask", "glove", "shoe", "shoes", "costume", "jewelry", "ring",
                             "bag", "leash", "hat", "laces", "wristband", "charm"],
    "Body-Part": ["eyes", "eye", "ears", "ear", "tongue", "body", "skin", "lips", "lipstick", "makeup", "tattoo",
                  "red eye"],
    "Nature": ["flower", "flowers", "water", "sky", "sun", "moon", "plant", "weather", "clouds", "ocean", "beach"],
    "Manmade-Structure": ["cabinets", "chair", "ceiling", "stand", "basket", "broom", "umbrella", "guitar",
                          "pickguard", "phone", "camera", "bottle", "battery", "pillow", "trophy", "stick", "ball",
                          "weapon", "gun", "lightsaber", "light saber", "cables", "rope", "ropes", "sign", "trash",
                          "lights", "lens", "money", "sand castle"],
    "Logo": ["flag", "symbol", "emoji"],
    "Animal": ["fish", "feather"],
    "Food": ["beer"],
    "Media": ["magazine", "screen", "images", "poster", "banner", "art", "animation", "border", "waveform", "date"],
    "Text/Patterns": ["pattern", "texture", "watermark", "tag", "design"],
    "Vehicle": ["car", "cars", "truck", "trucks", "bike", "bikes", "bicycle", "motorcycle", "motorbike", "scooter",
                "bus", "van", "boat", "ship", "plane", "airplane", "aircraft", "helicopter", "train", "tractor"],
}
COLOUR_VERBS = {"change", "make", "turn", "alter", "paint"}
COLOUR_WORDS = {"color", "colour", "colors", "colours", "colored", "coloured", "red", "orange", "yellow", "green",
                "blue", "purple", "violet", "pink", "brown", "black", "white", "gray", "grey", "gold", "golden",
                "silver", "beige", "teal", "cyan", "magenta"}
FORMAT_WORDS = {"transparent", "vector", "smaller", "bigger", "larger", "square", "png", "jpg", "jpeg", "pdf", "hd",
                "resolution", "printable", "wallpaper"}
ENHANCE_REMOVALS = {"flash", "glare", "lens flare", "reflection", "reflections", "shadow", "shadows", "shadowing",
                    "red eye", "noise", "filter", "water spots"}
BACKGROUND_REMOVALS = {"isolate", "extract"}


def normalize(label: str, allowed: dict) -> str | None:
    key = label.strip().strip(".").strip()
    for name in allowed:
        if key.lower() == name.lower():
            return name
    target = ALIASES.get(key.lower().replace("_", " ").replace("-", " ")) or ALIASES.get(key.lower())
    return target if target in allowed else None


@dataclass
class RequestAnalysis:
    sample_id: str
    model: str
    prompt: str
    instruction: str
    categories: list[dict] = field(default_factory=list)
    raw: str = ""
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
