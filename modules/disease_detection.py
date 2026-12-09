"""
disease_detection.py - identify a plant disease from a leaf photo.

The model is trained by training/train_disease_model.py and saved to
models/disease_mobilenetv2.pt together with models/disease_labels.json.
This file only loads it and explains the result.

PyTorch is imported INSIDE the functions on purpose:
  * the website still starts and every other page still works if PyTorch
    is missing, and
  * importing PyTorch takes a couple of seconds, which we do not want to pay
    on the home page.

We only ever report the classes the model was actually trained on. If the
photo does not look like any of them the model still has to pick one, so we
flag the answer as unreliable instead of pretending it is correct.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "disease_mobilenetv2.pt"
LABELS_FILE = ROOT / "models" / "disease_labels.json"
METRICS_FILE = ROOT / "models" / "disease_metrics.json"

IMAGE_SIZE = (224, 224)

CONFIDENCE_THRESHOLD = 0.55

MARGIN_THRESHOLD = 0.10

TTA_VIEWS = [
    (256, False),
    (256, True),
    (224, False),
    (224, True),
]

AGREEMENT_THRESHOLD = 0.75

_cache = {"model": None, "labels": None, "metrics": None}


DISEASE_INFO = {
    "corn|common_rust": {
        "symptoms": "Small cinnamon-brown powdery pustules scattered on both "
        "surfaces of the leaf. Pustules rupture and release reddish-brown spores.",
        "prevention": "Grow rust-resistant hybrids, sow early so the crop escapes "
        "the worst period, and clear volunteer maize plants between seasons.",
        "management": "Remove badly affected lower leaves, keep the crop well fed "
        "but avoid excess nitrogen, and rotate away from maize for a season.",
    },
    "corn|gray_leaf_spot": {
        "symptoms": "Long, narrow rectangular grey-to-tan lesions that run parallel "
        "to the leaf veins and later join together, blighting the leaf.",
        "prevention": "Use tolerant hybrids, rotate with a non-cereal crop, and "
        "plough crop residue back into the soil to speed up its breakdown.",
        "management": "Improve air movement between plants, avoid continuous maize, "
        "and manage irrigation so the canopy does not stay wet for long.",
    },
    "corn|northern_leaf_blight": {
        "symptoms": "Long cigar-shaped grey-green lesions, 3-15 cm, that turn tan. "
        "They start on the lower leaves and move upwards.",
        "prevention": "Plant resistant hybrids and rotate the field out of maize "
        "for at least one season.",
        "management": "Remove and destroy infected residue after harvest, and avoid "
        "working in a wet field, which spreads the spores.",
    },
    "corn|healthy": {
        "symptoms": "No disease symptoms detected. Leaves look uniformly green with "
        "no lesions, pustules or discolouration.",
        "prevention": "Keep up balanced fertilisation, timely irrigation and "
        "regular field scouting so problems are spotted early.",
        "management": "No action needed. Continue normal crop care and re-check "
        "the field every week.",
    },
    "potato|early_blight": {
        "symptoms": "Dark brown spots with concentric rings (target-board pattern) "
        "on older leaves first, often with a yellow halo around each spot.",
        "prevention": "Use certified disease-free seed tubers, rotate away from "
        "potato and tomato, and space plants for good airflow.",
        "management": "Remove and destroy affected leaves, water at the base rather "
        "than overhead, and keep the crop well nourished.",
    },
    "potato|late_blight": {
        "symptoms": "Water-soaked grey-green patches that quickly turn brown-black, "
        "often with a white mouldy growth on the underside in humid weather.",
        "prevention": "Plant certified seed, avoid dense planting, and earth up "
        "ridges well so the tubers are protected.",
        "management": "This spreads very fast in cool wet weather. Act immediately: "
        "remove infected plants, cut and destroy the haulm if needed, and contact "
        "your local agriculture officer or KVK for the current recommended control.",
    },
    "potato|healthy": {
        "symptoms": "No disease symptoms detected. Leaf colour is even and there "
        "are no lesions on the leaflets.",
        "prevention": "Use certified seed tubers each season, rotate crops and "
        "store tubers in a cool, dry, ventilated place.",
        "management": "No action needed. Keep scouting, especially in humid spells.",
    },
    "rice|brown_spot": {
        "symptoms": "Oval to round brown spots with a dark rim and a lighter centre "
        "on the leaves, which can merge and dry the leaf.",
        "prevention": "Use clean seed, treat seed before sowing, and avoid a "
        "deficiency of potassium or silicon in the soil.",
        "management": "Drain the field for a short period, apply balanced fertiliser "
        "and remove badly affected stubble after harvest.",
    },
    "rice|leaf_blast": {
        "symptoms": "Spindle-shaped (diamond) lesions with a grey-white centre and "
        "a brown border, sometimes with a yellow halo.",
        "prevention": "Grow resistant varieties and avoid very high nitrogen doses, "
        "which make the plant more susceptible.",
        "management": "Maintain a shallow water layer, stop extra nitrogen for now, "
        "and remove infected residue from the field.",
    },
    "rice|neck_blast": {
        "symptoms": "Brown-black rot at the neck of the panicle, which makes the "
        "panicle bend over and the grains stay chaffy and unfilled.",
        "prevention": "Use resistant varieties, sow at the recommended time and "
        "avoid excess nitrogen at the booting stage.",
        "management": "Once the neck is infected the grain loss is already high - "
        "remove infected panicles and consult your local agriculture officer about "
        "the control recommended for your area.",
    },
    "rice|healthy": {
        "symptoms": "No disease symptoms detected. Leaves are a uniform green with "
        "no spots or lesions.",
        "prevention": "Keep the water level steady, split the nitrogen into doses "
        "and scout the field regularly.",
        "management": "No action needed. Continue normal crop care.",
    },
    "sugarcane|bacterial_blight": {
        "symptoms": "Water-soaked stripes on the leaf which dry to pale brown, and "
        "the young shoot may rot and die. A cut stem shows a dull discoloured area.",
        "prevention": "Plant healthy setts from a disease-free nursery and rotate "
        "with a non-sugarcane crop.",
        "management": "Uproot and destroy infected clumps, avoid cutting seed from "
        "an affected field, and improve field drainage.",
    },
    "sugarcane|red_rot": {
        "symptoms": "Yellowing and drying of the leaves from the third or fourth "
        "leaf inwards, and a cut cane shows reddened tissue with white patches "
        "across it and a smell like vinegar or alcohol.",
        "prevention": "Use disease-free setts, treat setts before planting and "
        "follow a crop rotation.",
        "management": "Red rot is soil and planting-material borne and it spreads "
        "fast. Remove and burn affected clumps - do not leave them in the field - "
        "and take advice from your local agriculture officer before replanting.",
    },
    "sugarcane|healthy": {
        "symptoms": "No disease symptoms detected. Leaves are evenly green and the "
        "cane is firm.",
        "prevention": "Plant healthy setts and keep the field free of standing "
        "water.",
        "management": "No action needed. Continue normal crop care.",
    },
    "wheat|brown_rust": {
        "symptoms": "Small round orange-brown pustules scattered at random over the "
        "leaf surface and the leaf sheath, giving a rusty look.",
        "prevention": "Grow rust-resistant varieties and sow at the recommended "
        "time for your region.",
        "management": "Monitor the field closely - brown rust can build up quickly "
        "in warm humid weather. Ask your local agriculture officer about the rust "
        "advisory for your area.",
    },
    "wheat|yellow_rust": {
        "symptoms": "Bright yellow powdery pustules arranged in lines along the "
        "leaf veins, mostly on the upper surface.",
        "prevention": "Use resistant varieties, avoid late sowing and avoid excess "
        "nitrogen.",
        "management": "Yellow rust spreads very fast in cool moist weather. Report "
        "it to your local agriculture officer or KVK early and follow the regional "
        "advisory.",
    },
    "wheat|healthy": {
        "symptoms": "No disease symptoms detected. Leaves are evenly green with no "
        "pustules or blotches.",
        "prevention": "Sow improved varieties at the right time and follow a "
        "cereal-pulse rotation.",
        "management": "No action needed. Keep scouting, particularly after rain.",
    },
}

GENERIC_INFO = {
    "symptoms": "The model recognised a leaf, but we have no prepared description "
    "for this exact class.",
    "prevention": "Follow normal good practice: clean seed, crop rotation, "
    "balanced fertiliser and good airflow between plants.",
    "management": "Please confirm the problem with your local agriculture officer "
    "or Krishi Vigyan Kendra (KVK) before spending money on treatment.",
}


def get_labels() -> list:
    """Every class the model was trained on, read from models/disease_labels.json."""
    if _cache["labels"] is None:
        if not LABELS_FILE.exists():
            return []
        with open(LABELS_FILE, encoding="utf-8") as handle:
            _cache["labels"] = json.load(handle).get("labels", [])
    return _cache["labels"]


def get_metrics() -> dict:
    """Measured test results written by the training script."""
    if _cache["metrics"] is None:
        if not METRICS_FILE.exists():
            return {}
        with open(METRICS_FILE, encoding="utf-8") as handle:
            _cache["metrics"] = json.load(handle)
    return _cache["metrics"]


def split_label(label: str) -> tuple:
    """
    Turn "Corn___Common_Rust" into ("Corn", "Common Rust").

    The training dataset is not perfectly consistent - some folders use three
    underscores and some use one - so both forms are handled here.
    """
    if "___" in label:
        crop, disease = label.split("___", 1)
    elif "_" in label:
        crop, disease = label.split("_", 1)
    else:
        crop, disease = label, "Unknown"
    return crop.strip(), disease.replace("_", " ").strip()


def _classes_for_crop(labels: list, crop: str) -> list:
    """
    The positions in `labels` that belong to the chosen crop.

    This is what keeps a rice leaf from being reported as a sugarcane disease:
    once the farmer says which plant it is, only that plant's classes may win.
    An empty or unknown crop keeps every class available (the old behaviour).
    """
    if not crop or not crop.strip():
        return list(range(len(labels)))
    wanted = crop.strip().lower()
    indices = [
        index
        for index, label in enumerate(labels)
        if split_label(label)[0].lower() == wanted
    ]
    return indices or list(range(len(labels)))


def _detect_crop(labels: list, probabilities: list) -> str:
    """
    Work out the plant automatically, without the farmer typing a name.

    Every class already says which plant it belongs to ("Rice___Brown_Spot").
    Adding up the class probabilities per plant and keeping the largest total
    is a small hierarchical step: first decide the plant, then the disease.
    It gives a steadier plant decision than looking at one single class alone,
    because several diseases of the same plant can share the probability.
    """
    totals = {}
    for label, score in zip(labels, probabilities):
        name = split_label(label)[0]
        totals[name] = totals.get(name, 0.0) + float(score)
    return max(totals, key=totals.get)


def is_ready() -> bool:
    """True when both the trained model and its label list are on disk."""
    return MODEL_FILE.exists() and LABELS_FILE.exists()


def _load_model():
    """Load the PyTorch model once. Returns None if PyTorch is unavailable."""
    if _cache["model"] is None:
        if not MODEL_FILE.exists():
            return None
        try:
            import torch
        except ImportError:
            return None

        checkpoint = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)

        from torch import nn
        from torchvision import models

        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features,
                                        len(checkpoint["classes"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _cache["model"] = model
    return _cache["model"]


def _build_view_pipeline(resize: int, mirror: bool):
    """
    Build ONE test-time-augmentation view.

    For the plain view (resize=256, mirror=False) this is exactly the
    Resize(256) + CenterCrop(224) pipeline used in training
    (build_transforms(False) in train_disease_model.py) and on the website
    before. Keeping that identical is what makes the predictions correct.
    """
    from torchvision import transforms

    steps = [transforms.Resize(resize), transforms.CenterCrop(IMAGE_SIZE[0])]
    if mirror:
        steps.append(transforms.RandomHorizontalFlip(p=1.0))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
    return transforms.Compose(steps)


def _prepare_views(image_path: Path):
    """
    Turn one photo into a small batch of augmented views (TTA).

    The photo is opened once and every view is built from the same pixels, so
    the extra views cost almost nothing. Returns a tensor shaped
    [views, 3, 224, 224].
    """
    import torch
    from PIL import Image

    pipelines = [_build_view_pipeline(resize, mirror) for resize, mirror in TTA_VIEWS]

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        tensors = [pipeline(rgb) for pipeline in pipelines]
    return torch.stack(tensors)


def predict(image_path: Path, crop: str = None) -> dict:
    """
    Look at one leaf photo and describe what the model thinks it is.

    `crop` lets the caller pass the plant (Corn, Potato, Rice, Sugarcane or
    Wheat) when it is already known. When it is left empty the plant is
    detected FROM the photo by adding up the class probabilities per plant.
    Either way the answer is restricted to that one plant's classes, which
    stops a rice leaf from being reported as a sugarcane disease.

    Always returns a dictionary with an "ok" flag. When ok is False, "error"
    explains the problem - we never present a guess as a result.
    """
    if not is_ready():
        return {
            "ok": False,
            "model_ready": False,
            "error": "The plant disease model is not available yet. Train it with "
            "'python training/train_disease_model.py' and restart the app.",
        }

    model = _load_model()
    if model is None:
        return {
            "ok": False,
            "model_ready": False,
            "error": "The model file exists but PyTorch could not be loaded. "
            "Install it with: pip install torch torchvision",
        }

    labels = get_labels()
    if not labels:
        return {"ok": False, "model_ready": True, "error": "The class label list is empty."}

    try:
        import torch

        batch = _prepare_views(image_path)
        with torch.no_grad():
            outputs = model(batch)
            per_view = torch.softmax(outputs, dim=1)
            probabilities = per_view.mean(dim=0).tolist()
    except Exception as error:
        return {
            "ok": False,
            "model_ready": True,
            "error": f"Could not read that image ({error}). Please upload a normal "
            "JPG or PNG photo of a single leaf.",
        }

    detected_crop = crop.strip() if crop and crop.strip() else _detect_crop(labels, probabilities)
    allowed = _classes_for_crop(labels, detected_crop)

    ranked = sorted(
        ({"label": labels[index], "confidence": float(probabilities[index])}
         for index in allowed),
        key=lambda item: item["confidence"],
        reverse=True,
    )

    best = ranked[0]
    confidence = best["confidence"]
    crop, disease = split_label(best["label"])

    info = DISEASE_INFO.get(f"{crop.lower()}|{disease.lower().replace(' ', '_')}", GENERIC_INFO)

    winner = labels.index(best["label"])
    view_choices = [
        max(allowed, key=lambda index: float(per_view[view][index]))
        for view in range(per_view.shape[0])
    ]
    agreement = view_choices.count(winner) / len(view_choices)
    margin = ranked[0]["confidence"] - ranked[1]["confidence"] if len(ranked) > 1 else 1.0

    low_confidence = confidence < CONFIDENCE_THRESHOLD
    close_call = margin < MARGIN_THRESHOLD
    views_split = agreement < AGREEMENT_THRESHOLD
    uncertain = low_confidence or close_call or views_split

    warning = None
    if uncertain:
        reasons = []
        if low_confidence:
            reasons.append(f"it is only {confidence:.1%} confident")
        if close_call:
            reasons.append("the top two classes are almost tied")
        if views_split:
            reasons.append("the augmented views disagreed with each other")
        warning = (
            "This answer is not reliable because " + ", ".join(reasons) + ". The "
            "photo may not be a clear leaf from one of the supported crops "
            f"({', '.join(sorted({split_label(name)[0] for name in labels}))}). "
            "Treat the result below as a weak hint and try a close-up photo of a "
            "single leaf against a plain background."
        )

    return {
        "ok": True,
        "error": None,
        "model_ready": True,
        "label": best["label"],
        "crop": crop,
        "disease": disease,
        "is_healthy": disease.lower() == "healthy",
        "confidence": confidence,
        "uncertain": uncertain,
        "warning": warning,
        "tta_views": len(TTA_VIEWS),
        "agreement": round(float(agreement), 3),
        "margin": round(float(margin), 3),
        "symptoms": info["symptoms"],
        "prevention": info["prevention"],
        "management": info["management"],
        "top_k": [
            {"label": item["label"], "crop": split_label(item["label"])[0],
             "disease": split_label(item["label"])[1], "confidence": item["confidence"]}
            for item in ranked[:3]
        ],
    }
