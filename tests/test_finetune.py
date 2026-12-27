import re

from project.finetune import (CLASSES, UNRECOGNIZED, build_messages, lora_target_regex,
                              mask_labels, parse_diagnosis, target_text)


def test_parse_diagnosis_reads_the_diagnosis_line():
    assert parse_diagnosis("Diagnóstico: roya\nSíntomas: manchas") == "roya"
    assert parse_diagnosis("Diagnóstico: Ojo de gallo\nSíntomas: ...") == "ojo de gallo"
    assert parse_diagnosis("Diagnóstico: sana") == "sana"
    assert parse_diagnosis("No estoy seguro") == UNRECOGNIZED


def test_target_text_round_trips_for_every_class():
    for label in CLASSES:
        text = target_text(label, key="Roya/Roya 1001.jpg")
        assert text.startswith(f"Diagnóstico: {label}\nSíntomas: ")
        assert parse_diagnosis(text) == label


def test_target_text_is_deterministic():
    assert target_text("roya", "a.jpg") == target_text("roya", "a.jpg")


def test_messages_have_answer_only_when_labelled():
    assert len(build_messages()) == 1
    assert build_messages("sana", "x")[-1]["role"] == "assistant"


def test_mask_labels_keeps_only_the_answer():
    marker = [7, 8]
    ids = [1, 7, 8, 2, 3, 7, 8, 4, 5, 0, 0]   # dos apariciones del marcador; 0 = relleno
    labels = mask_labels(ids, marker, pad_id=0)
    assert labels == [-100] * 7 + [4, 5, -100, -100]


def test_mask_labels_without_marker_ignores_everything():
    assert mask_labels([1, 2, 3], [9], pad_id=None) == [-100, -100, -100]


def test_lora_target_regex_skips_vision_and_first_layers():
    target = lora_target_regex(2)
    match = lambda name: re.fullmatch(target, name) is not None  # noqa: E731
    assert match("model.language_model.layers.2.self_attn.q_proj")
    assert match("model.language_model.layers.10.mlp.down_proj")
    assert match("model.layers.35.self_attn.o_proj")
    assert not match("model.language_model.layers.0.self_attn.q_proj")
    assert not match("model.language_model.layers.1.mlp.up_proj")
    assert not match("model.visual.blocks.4.mlp.gate_proj")
    assert not match("model.visual.layers.4.mlp.gate_proj")
    assert not match("lm_head")
