"""CP3: QLoRA fine-tuning of Qwen2.5-VL-3B-Instruct for coffee leaf diagnosis.

Mejora acordada con el profesor: ajuste fino con QLoRA del mismo VLM de la línea base,
selección del punto de control con la partición de validación y comparación contra la
línea base con el mismo prompt, la misma partición de prueba y BRACOL.

Este módulo lo usa `notebooks/02_cp3_qlora_finetuning.ipynb` (Colab, GPU T4). Las
funciones de texto (objetivo de entrenamiento, lectura del diagnóstico, máscara de
etiquetas) no necesitan GPU y tienen pruebas en `tests/test_finetune.py`.

Dependencias para entrenar: torch, transformers, peft, bitsandbytes, accelerate,
scikit-learn, scipy, pillow, pandas. Los pesos del adaptador NO se suben al repositorio:
se guardan en Google Drive y el enlace va en el README.
"""
from __future__ import annotations

import re
import unicodedata
import zlib

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
CLASSES = ["sana", "roya", "ojo de gallo"]
UNRECOGNIZED = "no reconocida"
IMAGE_SIDE = 768  # mismo tamaño que la línea base del CP2

# Mismo prompt que la línea base (CP2), para que la comparación sea justa.
PROMPT = ("Eres un fitopatólogo especialista en café. Observa la hoja de la imagen. "
          "Responde en español con este formato exacto:\n"
          "Diagnóstico: <sana | roya | ojo de gallo>\n"
          "Síntomas: <una frase con lo que ves>")

# El dataset solo trae la clase. Para no romper el formato del prompt, la línea de síntomas
# del objetivo es una descripción típica de cada clase (dos variantes). Por eso, tras el
# ajuste, la frase de síntomas NO es evidencia de lo que el modelo ve: solo se evalúa la clase.
SYMPTOMS = {
    "sana": [
        "Hoja verde y uniforme, sin manchas ni lesiones visibles.",
        "Lámina foliar sana, de color verde parejo y sin lesiones.",
    ],
    "roya": [
        "Manchas amarillas a anaranjadas con polvillo anaranjado, sobre todo en el envés.",
        "Manchas cloróticas amarillentas con pústulas anaranjadas pulverulentas.",
    ],
    "ojo de gallo": [
        "Manchas circulares pardas a gris claro, de borde bien definido.",
        "Lesiones redondas de color pardo claro y bordes netos, que pueden desprenderse.",
    ],
}

DEFAULT_HPARAMS = {
    "lora_r": 8,               # rango del artículo base (Li et al., 2026)
    "lora_alpha": 16,          # alfa = 2r
    "lora_dropout": 0.05,
    "skip_first_layers": 2,    # las 2 primeras capas del LLM sin adaptador, como en el artículo
    "learning_rate": 2e-4,
    "epochs": 3,
    "batch_size": 1,
    "grad_accum": 8,           # lote efectivo de 8
    "warmup_ratio": 0.03,
    "lr_scheduler": "cosine",
    "max_grad_norm": 1.0,
    "seed": 42,
}


# --------------------------------------------------------------------------- texto

def normalize(text: str) -> str:
    """Minúsculas, sin tildes y sin guiones (igual que en el CP2)."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return text.replace("_", " ").replace("-", " ")


def parse_diagnosis(output: str) -> str:
    """Extrae la clase de la línea «Diagnóstico:»; misma regla que la línea base."""
    s = normalize(output)
    m = re.search(r"diagnostico\s*:\s*([a-z ]+)", s)
    s = m.group(1) if m else s
    if "ojo" in s or "gallo" in s:
        return "ojo de gallo"
    if "roya" in s or "rust" in s:
        return "roya"
    if any(w in s for w in ("sana", "sano", "saludable", "healthy")):
        return "sana"
    return UNRECOGNIZED


def target_text(label: str, key: str = "") -> str:
    """Respuesta que el modelo debe aprender para una imagen de la clase `label`."""
    if label not in SYMPTOMS:
        raise ValueError(f"Clase desconocida: {label!r}")
    variants = SYMPTOMS[label]
    symptom = variants[zlib.crc32(key.encode("utf-8")) % len(variants)]
    return f"Diagnóstico: {label}\nSíntomas: {symptom}"


def build_messages(label: str | None = None, key: str = "") -> list[dict]:
    """Conversación en el formato de chat de Qwen2.5-VL (con respuesta si hay etiqueta)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    if label is not None:
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": target_text(label, key)}]})
    return messages


def mask_labels(input_ids: list[int], marker: list[int], pad_id: int | None,
                ignore_index: int = -100) -> list[int]:
    """Etiquetas para la pérdida: solo cuentan los tokens de la respuesta del asistente.

    Todo hasta el último `marker` («<|im_start|>assistant\\n») inclusive y el relleno
    quedan en `ignore_index`. Si no aparece el marcador, se ignora toda la secuencia.
    """
    labels = [ignore_index] * len(input_ids)
    n = len(marker)
    start = None
    for i in range(len(input_ids) - n, -1, -1):
        if input_ids[i:i + n] == marker:
            start = i + n
            break
    if start is None:
        return labels
    for i in range(start, len(input_ids)):
        if pad_id is None or input_ids[i] != pad_id:
            labels[i] = input_ids[i]
    return labels


# --------------------------------------------------------------------------- modelo

def reduce_image(img, side: int = IMAGE_SIDE):
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((side, side))
    return img


def load_processor(model_id: str = MODEL_ID):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(model_id)


def lora_target_regex(skip_first_layers: int = 2) -> str:
    """Capas lineales del LLM que reciben LoRA: atención y MLP, sin el codificador visual
    ni las primeras `skip_first_layers` capas. PEFT la aplica con `re.fullmatch`."""
    skip = "|".join(str(i) for i in range(skip_first_layers)) or "-1"
    return (r"^(?!.*visual).*layers\.(?!(?:" + skip + r")\.)\d+\."
            r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$")


def load_qlora_model(hp: dict | None = None, model_id: str = MODEL_ID):
    """Modelo base en 4 bits (NF4) con adaptadores LoRA solo en el modelo de lenguaje.

    El codificador visual no se cuantiza ni se entrena. Las primeras `skip_first_layers`
    capas del LLM quedan sin adaptador (congelamiento selectivo del artículo base).
    """
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    hp = {**DEFAULT_HPARAMS, **(hp or {})}
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16,
                             llm_int8_skip_modules=["visual", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=bnb, dtype=torch.float16, device_map={"": 0})
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    cfg = LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
                     bias="none", target_modules=lora_target_regex(hp["skip_first_layers"]),
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


class LeafDataset:
    """Filas (ruta, clase) → imagen reducida + conversación con la respuesta objetivo."""

    def __init__(self, df, side: int = IMAGE_SIDE):
        self.paths = list(df["ruta"])
        self.labels = list(df["clase"])
        self.side = side

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            img = reduce_image(im, self.side)
        return {"image": img, "label": self.labels[i], "key": self.paths[i]}


class TrainCollator:
    """Tokeniza imagen + conversación y enmascara todo menos la respuesta del asistente."""

    def __init__(self, processor):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right"
        tok = processor.tokenizer
        self.marker = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.pad_id = tok.pad_token_id

    def __call__(self, batch):
        import torch
        texts = [self.processor.apply_chat_template(build_messages(b["label"], b["key"]),
                                                    tokenize=False, add_generation_prompt=False)
                 for b in batch]
        enc = self.processor(text=texts, images=[b["image"] for b in batch],
                             return_tensors="pt", padding=True)
        enc["labels"] = torch.tensor([mask_labels(ids, self.marker, self.pad_id)
                                      for ids in enc["input_ids"].tolist()])
        return enc


def training_args(output_dir: str, hp: dict | None = None, **overrides):
    from transformers import TrainingArguments
    hp = {**DEFAULT_HPARAMS, **(hp or {})}
    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"],
        gradient_accumulation_steps=hp["grad_accum"],
        learning_rate=hp["learning_rate"],
        lr_scheduler_type=hp["lr_scheduler"],
        warmup_steps=hp["warmup_ratio"],  # en transformers 5, un valor < 1 es una proporción
        max_grad_norm=hp["max_grad_norm"],
        optim="paged_adamw_8bit",
        fp16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=67,              # ≈ media época con 1 070 imágenes y lote efectivo 8
        save_total_limit=None,      # se guardan todos: la selección se hace en validación
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=hp["seed"],
        gradient_checkpointing=False,  # ya activado en el modelo
    )
    kwargs.update(overrides)
    return TrainingArguments(**kwargs)


# --------------------------------------------------------------------------- inferencia

def load_eval_model(model_id: str = MODEL_ID, adapter_dir: str | None = None):
    """Modelo base en float16, igual que en la línea base; con `adapter_dir`, le suma el
    adaptador LoRA y lo fusiona (merge) para generar a la misma velocidad que la línea base."""
    import torch
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16, device_map="auto")
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model.eval()


def generation_text(processor) -> str:
    return processor.apply_chat_template(build_messages(), tokenize=False, add_generation_prompt=True)


def diagnose_batch(model, processor, paths, max_new_tokens: int = 48):
    import torch
    from PIL import Image
    processor.tokenizer.padding_side = "left"
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(reduce_image(im))
    text = generation_text(processor)
    inputs = processor(text=[text] * len(imgs), images=imgs, return_tensors="pt",
                       padding=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, inputs["input_ids"].shape[1]:]
    return [s.strip() for s in processor.batch_decode(new, skip_special_tokens=True)]


def evaluate(model, processor, df, csv_path: str, batch_size: int = 8):
    """Evalúa por lotes y guarda cada lote en `csv_path`; si Colab se corta, retoma."""
    import os
    import pandas as pd
    import torch
    from tqdm.auto import tqdm

    done = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=["ruta"])
    pending = df[~df["ruta"].isin(done["ruta"])]
    bar = tqdm(total=len(pending), desc=os.path.basename(csv_path))
    k = 0
    while k < len(pending):
        chunk = pending.iloc[k:k + batch_size]
        try:
            outputs = diagnose_batch(model, processor, list(chunk["ruta"]))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print("Memoria llena: lote =", batch_size)
            continue
        rows = pd.DataFrame({"ruta": chunk["ruta"].values, "clase": chunk["clase"].values,
                             "salida": outputs, "pred": [parse_diagnosis(o) for o in outputs]})
        rows.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        k += len(chunk)
        bar.update(len(chunk))
    bar.close()
    return pd.read_csv(csv_path)


# --------------------------------------------------------------------------- métricas

def compute_metrics(df, classes=None, name: str = "test", n_boot: int = 1000, seed: int = 42):
    """Exactitud y F1 macro con IC 95 % por bootstrap, métricas por clase y matriz de confusión."""
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    classes = list(classes or CLASSES)
    y, p = df["clase"].to_numpy(), df["pred"].to_numpy()
    labels = classes + sorted(set(p) - set(classes))
    acc = accuracy_score(y, p)
    f1m = f1_score(y, p, labels=classes, average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        boot.append((accuracy_score(y[ix], p[ix]),
                     f1_score(y[ix], p[ix], labels=classes, average="macro", zero_division=0)))
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    rep = classification_report(y, p, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, p, labels=labels)
    return {
        "conjunto": name, "n": int(len(y)),
        "exactitud": round(float(acc), 4), "exactitud_IC95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
        "f1_macro": round(float(f1m), 4), "f1_macro_IC95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
        "por_clase": {c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
                      for c in classes},
        "no_reconocidas": int((p == UNRECOGNIZED).sum()),
        "matriz_confusion": {"etiquetas": labels, "valores": cm.tolist()},
    }


def mcnemar_exact(baseline_df, tuned_df) -> dict:
    """Prueba exacta de McNemar sobre las mismas imágenes (acierto de la línea base vs ajustado)."""
    from scipy.stats import binomtest
    m = baseline_df[["ruta", "clase", "pred"]].merge(tuned_df[["ruta", "pred"]], on="ruta",
                                                      suffixes=("_base", "_tuned"))
    ok_b = m["pred_base"] == m["clase"]
    ok_t = m["pred_tuned"] == m["clase"]
    b = int((ok_b & ~ok_t).sum())   # acertaba la línea base y falla el ajustado
    c = int((~ok_b & ok_t).sum())   # fallaba la línea base y acierta el ajustado
    p = binomtest(c, b + c, 0.5).pvalue if b + c else 1.0
    return {"n_pares": int(len(m)), "solo_base_acierta": b, "solo_ajustado_acierta": c,
            "p_valor": float(p)}


# --------------------------------------------------------------------------- control de fondo

def corner_features(path: str, frac: float = 0.18, side: int = 256):
    """Color de las 4 esquinas de la foto (donde normalmente no está la hoja).

    Si un clasificador simple acierta la clase solo con esto, el dataset tiene un atajo:
    el fondo (la sesión de captura) delata la clase sin mirar la enfermedad.
    """
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((side, side))
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]
    ch, cw = max(1, int(h * frac)), max(1, int(w * frac))
    feats = []
    for ys in (slice(0, ch), slice(h - ch, h)):
        for xs in (slice(0, cw), slice(w - cw, w)):
            for arr in (rgb, hsv):
                patch = arr[ys, xs].reshape(-1, 3)
                feats.extend(patch.mean(0))
                feats.extend(patch.std(0))
            hue_hist, _ = np.histogram(hsv[ys, xs, 0], bins=8, range=(0, 1))
            feats.extend(hue_hist / max(1, hue_hist.sum()))
    return np.array(feats, dtype=np.float32)


def background_control(train_df, test_df, seed: int = 42) -> dict:
    """Regresión logística con el color de las esquinas: entrenamiento → prueba."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    xtr = np.stack([corner_features(p) for p in train_df["ruta"]])
    xte = np.stack([corner_features(p) for p in test_df["ruta"]])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    clf.fit(xtr, train_df["clase"])
    pred = clf.predict(xte)
    return {"n_train": int(len(xtr)), "n_test": int(len(xte)),
            "exactitud": round(float(accuracy_score(test_df["clase"], pred)), 4),
            "f1_macro": round(float(f1_score(test_df["clase"], pred, average="macro")), 4),
            "azar": round(1 / test_df["clase"].nunique(), 4),
            "pred": list(pred)}
