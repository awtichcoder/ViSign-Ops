"""Schema SignTranslation, prompt, SentenceComposer (retry, fallback, cache), SentenceBuffer. Chỉ dùng mock."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from backend.compose import SentenceBuffer, SentenceComposer, TranslationCache
from backend.compose.prompt import (EXAMPLE_INPUT, EXAMPLE_OUTPUT, format_input, parse_input, rule_sentence,
                                    system_prompt)
from backend.config import Settings
from backend.llm.client import LLMClient
from backend.llm.mock import MockBackend
from backend.schemas.gloss import GlossPrediction
from backend.schemas.translation import (SignTranslation, error_category, error_items, load_rules, numeral,
                                         syllables)
from backend.validation_log import ValidationLogger
from backend.vocab import load_vocab, match_key

ITEMS = [("chúng tôi", 0.95), ("đi học", 0.90), ("ba", 0.88), ("tháng", 0.55)]


def tr(**kw: Any) -> dict[str, Any]:
    base = {"glosses": ["chúng tôi", "đi học", "ba", "tháng"], "sentence_vi": "Chúng tôi đi học ba tháng.",
            "confidence": 0.8, "uncertain_glosses": ["tháng"]}
    return {**base, **kw}


def types(e: pytest.ExceptionInfo[ValidationError]) -> set[str]:
    return {t for t, _, _ in error_items(e.value)}


# ---- schema ---------------------------------------------------------------------------------

def test_valid_translation_with_context() -> None:
    t = SignTranslation.model_validate(tr(), context={"input": ITEMS})
    assert t.glosses[0] == "chúng tôi" and t.uncertain_glosses == ["tháng"]


@pytest.mark.parametrize("data, err", [
    (tr(glosses=["cảm ơn", "đi học", "ba", "tháng"]), "gloss_not_in_vocab"),
    (tr(confidence=1.5), "less_than_equal"),
    (tr(confidence="0.8"), "confidence_type"),
    (tr(confidence=True), "confidence_type"),
    (tr(sentence_vi="   "), "string_too_short"),
    (tr(uncertain_glosses=["mẹ"]), "uncertain_not_subset"),
    ({**tr(), "note": "x"}, "extra_forbidden"),
    ({k: v for k, v in tr().items() if k != "uncertain_glosses"}, "missing"),
])
def test_intrinsic_errors(data: dict[str, Any], err: str) -> None:
    with pytest.raises(ValidationError) as ei:
        SignTranslation.model_validate(data)
    assert err in types(ei)


@pytest.mark.parametrize("data, err", [
    (tr(glosses=["đi học", "chúng tôi", "ba", "tháng"]), "gloss_mismatch"),           # sai thứ tự
    (tr(glosses=["chúng tôi", "đi học", "tháng"], uncertain_glosses=["tháng"]), "gloss_mismatch"),
    (tr(uncertain_glosses=[]), "uncertain_mismatch"),
    (tr(sentence_vi="Chúng tôi học ba tháng."), "gloss_missing_in_sentence"),         # đi học -> học
    (tr(sentence_vi="Ngày mai chúng tôi đi học ba tháng."), "reinterpretation"),     # thêm ý
])
def test_errors_against_input(data: dict[str, Any], err: str) -> None:
    with pytest.raises(ValidationError) as ei:
        SignTranslation.model_validate(data, context={"input": ITEMS})
    assert err in types(ei)


def test_vui_mung_must_not_become_cam_on() -> None:
    items = [("vui mừng", 0.9), ("bạn", 0.9)]
    bad = {"glosses": ["vui mừng", "bạn"], "sentence_vi": "Cảm ơn bạn.", "confidence": 0.9, "uncertain_glosses": []}
    with pytest.raises(ValidationError) as ei:
        SignTranslation.model_validate(bad, context={"input": items})
    assert "gloss_missing_in_sentence" in types(ei)
    both = {**bad, "sentence_vi": "Rất vui, cảm ơn bạn."}       # có "vui" nhưng vẫn thêm "cảm ơn"
    with pytest.raises(ValidationError) as ei:
        SignTranslation.model_validate(both, context={"input": items})
    assert "reinterpretation" in types(ei)
    ok = {**bad, "sentence_vi": "Rất vui được gặp bạn."}
    SignTranslation.model_validate(ok, context={"input": items})


def test_surface_variants_accepted() -> None:
    items = [("sức khỏe", 0.9), ("mẹ", 0.9), ("năm", 0.8)]
    data = {"glosses": ["sức khỏe", "mẹ", "năm"], "sentence_vi": "Má khoẻ không, đã 5 năm rồi?", "confidence": 0.7,
            "uncertain_glosses": []}
    SignTranslation.model_validate(data, context={"input": items})


def test_error_items_give_field_for_root_errors() -> None:
    with pytest.raises(ValidationError) as ei:
        SignTranslation.model_validate(tr(uncertain_glosses=[]), context={"input": ITEMS})
    assert ("uncertain_mismatch", "uncertain_glosses") in {(t, f) for t, f, _ in error_items(ei.value)}


def test_rules_come_from_vocab_file_and_cover_it() -> None:
    rules = load_rules()
    labels = load_vocab().labels
    assert set(rules.accepted) == set(labels)
    assert all(tuple(match_key(g).split()) in rules.accepted[g] for g in labels)          # chính gloss luôn được chấp nhận
    assert set(rules.forbidden) <= set(labels) and rules.forbidden_global
    assert rules.number["hai"] == 2 and ("2",) in rules.accepted["hai"]     # số đếm: tự chấp nhận chữ số
    assert not (Path("backend/resources/gloss_rules.json").exists())      # không còn file luật riêng


def test_tone_placement_and_case_folding() -> None:
    assert syllables("SỨC KHOẺ") == syllables("sức khỏe")
    assert load_vocab().find("sức khoẻ").gloss == "sức khỏe"
    assert numeral([10, 2]) == "12" and numeral([2, 10]) == "20" and numeral([2, 10, 3]) == "23"
    assert numeral([10, 5]) == "15" and numeral([1, 2, 3]) == "123" and numeral([10, 10]) is None


def sem(items: list[tuple[str, float]], sentence: str, level: str = "format+semantic") -> SignTranslation:
    data = {"glosses": [g for g, _ in items], "sentence_vi": sentence, "confidence": 0.8,
            "uncertain_glosses": [g for g, c in items if c < 0.6]}
    return SignTranslation.model_validate(data, context={"input": items, "semantic": level == "format+semantic"})


def _g(*glosses: str) -> list[tuple[str, float]]:
    return [(g, 0.9) for g in glosses]


# Câu ĐÚNG nhưng dùng cách viết khác gloss: phải được chấp nhận
CORRECT_VARIANTS = [
    (_g("hai", "tháng"), "Đã 2 tháng rồi."),                         # chữ số
    (_g("mười", "hai", "tháng"), "12 tháng."),                        # chuỗi số ghép thành một số
    (_g("mười", "năm", "tháng"), "Mười lăm tháng."),                  # năm -> lăm
    (_g("hai", "mười", "tháng"), "Hai mươi tháng."),                  # mười -> mươi
    (_g("bốn", "tháng"), "Tháng tư."),                                # bốn -> tư
    (_g("mẹ", "đồ ăn"), "Má nấu món ăn."),                            # mẹ -> má, đồ ăn -> món ăn
    (_g("chúng tôi", "đồ ăn"), "Chúng tôi ăn cơm."),                  # đồ ăn -> ăn
    (_g("sức khỏe", "bố"), "Ba khoẻ không?"),                         # sức khỏe -> khoẻ (dấu kiểu cũ), bố -> ba
    (_g("mẹ", "sức khỏe"), "MẸ CÓ KHỎE KHÔNG?"),                      # chữ hoa
    (_g("tháng", "làm việc"), "Tháng sau tôi đi làm."),               # tháng sau; làm việc -> đi làm
    (_g("vui mừng", "bạn"), "Mừng quá, gặp bạn rồi!"),                # vui mừng -> mừng
    (_g("giúp đỡ", "chị"), "Chị giúp em nhé."),                       # giúp đỡ -> giúp
    (_g("chào", "ông bà"), "Xin chào ông bà."),
]

# Câu SAI THẬT: đổi nghĩa, thiếu ý hoặc thêm ý: phải bị chặn ở tầng semantic
WRONG = [
    (_g("vui mừng", "bạn"), "Cảm ơn bạn.", "gloss_missing_in_sentence"),            # suy diễn vui mừng -> cảm ơn
    (_g("hai", "tháng"), "3 tháng.", "gloss_missing_in_sentence"),                  # sai số
    (_g("mười", "hai", "tháng"), "21 tháng.", "gloss_missing_in_sentence"),         # ghép số sai thứ tự
    (_g("bố", "sức khỏe"), "Mẹ khỏe không?", "gloss_missing_in_sentence"),          # đổi người
    (_g("tháng", "đi học"), "Tháng này đi học, ngày mai nghỉ.", "reinterpretation"),  # thêm ý "ngày mai"
    (_g("chúng tôi", "giúp đỡ", "bạn"), "Chúng tôi giúp bạn, cảm ơn nhiều.", "reinterpretation"),
]


@pytest.mark.parametrize("items, sentence", CORRECT_VARIANTS)
def test_semantic_accepts_variant_spellings(items: list[tuple[str, float]], sentence: str) -> None:
    sem(items, sentence)


@pytest.mark.parametrize("items, sentence, err", WRONG)
def test_semantic_rejects_truly_wrong(items: list[tuple[str, float]], sentence: str, err: str) -> None:
    with pytest.raises(ValidationError) as ei:
        sem(items, sentence)
    assert types(ei) == {err} and error_category(err) == "semantic"


@pytest.mark.parametrize("items, sentence, err", WRONG)
def test_format_level_skips_semantic_but_keeps_format(items: list[tuple[str, float]], sentence: str,
                                                      err: str) -> None:
    sem(items, sentence, level="format")                         # câu sai nghĩa vẫn qua ở mức format
    with pytest.raises(ValidationError) as ei:                     # nhưng lỗi trường vẫn bị chặn
        SignTranslation.model_validate({"glosses": ["bạn"], "sentence_vi": sentence, "confidence": 0.8,
                                        "uncertain_glosses": []}, context={"input": items, "semantic": False})
    assert error_category(next(iter(types(ei)))) == "format"


def test_error_categories() -> None:
    assert error_category("json_invalid") == "format" and error_category("extra_forbidden") == "format"
    assert error_category("gloss_mismatch") == "format" and error_category("confidence_type") == "format"
    assert error_category("reinterpretation") == "semantic" and error_category("llm_http") == "call"


# ---- prompt ---------------------------------------------------------------------------------

def test_prompt_example_uses_only_vocab_and_passes_schema() -> None:
    items = parse_input(EXAMPLE_INPUT)
    assert all(g in load_vocab() for g, _ in items)
    SignTranslation.model_validate_json(EXAMPLE_OUTPUT, context={"input": items})


def test_prompt_has_no_reinterpretation_rule_and_one_example() -> None:
    p = system_prompt()
    assert '"vui mừng" không được dịch thành "cảm ơn"' in p
    assert p.count("Input:") == 1 and "< 0.6" in p
    for removed in ("tôi:", "học:", "ngày mai"):          # ví dụ cũ của đặc tả, không còn trong từ điển
        assert removed not in p.replace("chúng tôi:", "").replace("đi học:", "")


def test_input_format_roundtrip() -> None:
    assert format_input(ITEMS) == "chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55"
    assert parse_input(format_input(ITEMS)) == ITEMS
    assert rule_sentence(["bạn", "hiểu"]) == "Bạn hiểu."


# ---- composer ---------------------------------------------------------------------------------

def make_composer(tmp_path: Path, faults: list[str] | None = None, **kw: Any) -> tuple[SentenceComposer, MockBackend]:
    s = Settings(_env_file=None, mock_llm=True)  # type: ignore[call-arg]
    mock = MockBackend(faults=faults or [])
    comp = SentenceComposer(LLMClient(mock, s), s, cache=TranslationCache(16),
                            logger=ValidationLogger(tmp_path / "compose.jsonl", stage="compose"), **kw)
    return comp, mock


def read_log(tmp_path: Path) -> list[dict[str, Any]]:
    p = tmp_path / "compose.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def test_single_gloss_skips_llm(tmp_path: Path) -> None:
    comp, mock = make_composer(tmp_path)
    res = comp.compose([("vui mừng", 0.55)])
    assert res.source == "single" and mock.calls == 0 and res.first_pass_ok is None
    assert res.translation.sentence_vi == "Vui mừng" and res.translation.uncertain_glosses == ["vui mừng"]


def test_accepts_gloss_predictions(tmp_path: Path) -> None:
    comp, _ = make_composer(tmp_path)
    preds = [GlossPrediction(gloss="bạn", confidence=0.9, window_start_ms=0, window_end_ms=2667),
             GlossPrediction(gloss="hiểu", confidence=0.5, window_start_ms=500, window_end_ms=3167)]
    res = comp.compose(preds)
    assert res.source == "llm" and res.first_pass_ok and res.translation.uncertain_glosses == ["hiểu"]


def test_cache_hit_avoids_second_call(tmp_path: Path) -> None:
    comp, mock = make_composer(tmp_path)
    first = comp.compose(ITEMS)
    again = comp.compose([("chúng tôi", 0.9), ("đi học", 0.8), ("ba", 0.7), ("tháng", 0.5)])  # cùng gloss, cùng nhóm "không chắc"
    assert first.source == "llm" and again.source == "cache" and mock.calls == 1
    assert again.input_tokens == 0 and comp.cache.hit_rate == 0.5
    changed = comp.compose([("chúng tôi", 0.9), ("đi học", 0.8), ("ba", 0.7), ("tháng", 0.9)])  # tháng giờ chắc chắn
    assert changed.source == "llm" and mock.calls == 2


def test_retry_with_error_feedback_then_success(tmp_path: Path) -> None:
    comp, mock = make_composer(tmp_path, faults=["bad_json", "reinterpret", "ok"])
    res = comp.compose([("vui mừng", 0.9), ("bạn", 0.8)])
    assert res.source == "llm" and res.attempts == 3 and res.retries == 2 and res.first_pass_ok is False
    assert [e[1] for e in res.errors] == ["json_invalid", "gloss_missing_in_sentence"]
    retry = mock.requests[1]
    # chỉ gửi: system + input + đầu ra lỗi gần nhất + thông báo lỗi ngắn (không cộng dồn hội thoại)
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert "sai schema" in retry[3]["content"] and len(mock.requests[2]) == 4
    log = read_log(tmp_path)
    assert [(r["attempt"], r["error_type"]) for r in log] == [(1, "json_invalid"), (2, "gloss_missing_in_sentence")]
    assert log[0]["stage"] == "compose" and log[0]["raw_output"].startswith("Đây là")
    assert res.input_tokens > 0 and res.output_tokens > 0


def test_log_and_trace_carry_backend_model_prompt_level_category(tmp_path: Path) -> None:
    comp, _ = make_composer(tmp_path, faults=["bad_json", "reinterpret", "ok"])
    res = comp.compose([("vui mừng", 0.9), ("bạn", 0.8)])
    log = read_log(tmp_path)
    assert [r["category"] for r in log] == ["format", "semantic"]
    for r in log:
        assert (r["llm_backend"], r["model"], r["prompt_version"], r["validation_level"]) == \
            ("mock", "mock", "v1", "format+semantic")
    attrs = res.trace_attributes()
    assert attrs["llm.backend"] == "mock" and attrs["llm.model"] == "mock"
    assert attrs["compose.prompt_version"] == "v1" and attrs["compose.validation_level"] == "format+semantic"
    assert (attrs["compose.errors.format"], attrs["compose.errors.semantic"], attrs["compose.errors.call"]) == (1, 1, 0)
    single = comp.compose([("bạn", 0.9)])                       # không gọi LLM vẫn có nhãn
    assert single.trace_attributes()["llm.backend"] == "mock"


def test_validation_level_format_accepts_reinterpretation(tmp_path: Path) -> None:
    comp, _ = make_composer(tmp_path, faults=["reinterpret"], validation_level="format")
    res = comp.compose([("vui mừng", 0.9), ("bạn", 0.8)])
    assert res.source == "llm" and res.first_pass_ok and res.translation.sentence_vi.startswith("Cảm ơn")
    assert res.trace_attributes()["compose.validation_level"] == "format"
    s = Settings(_env_file=None, validation_level="format")  # type: ignore[call-arg]
    assert SentenceComposer.from_settings(s, logger=ValidationLogger(tmp_path / "x.jsonl", "compose")).validation_level == "format"
    assert Settings(_env_file=None).validation_level == "format+semantic"  # type: ignore[call-arg]


def test_real_backend_is_labelled_real(tmp_path: Path) -> None:
    class Fake:
        name = "openai"
    s = Settings(_env_file=None, mock_llm=False, openai_model="m-x")  # type: ignore[call-arg]
    assert LLMClient(Fake(), s).backend_kind == "real" and LLMClient(Fake(), s).model == "m-x"  # type: ignore[arg-type]


def test_retry_without_error_feedback_resends_original(tmp_path: Path) -> None:
    comp, mock = make_composer(tmp_path, faults=["missing_field", "ok"], retry_with_error=False)
    res = comp.compose(ITEMS)
    assert res.source == "llm" and res.attempts == 2
    assert mock.requests[1] == mock.requests[0]


@pytest.mark.parametrize("retries, calls", [(0, 1), (1, 2), (3, 4)])
def test_fallback_after_max_retries(tmp_path: Path, retries: int, calls: int) -> None:
    comp, mock = make_composer(tmp_path, faults=["wrong_gloss"], max_retries=retries)
    res = comp.compose([("bố", 0.9), ("hiểu", 0.5)])
    assert res.source == "fallback" and mock.calls == calls and res.schema_valid
    t = res.translation
    assert t.sentence_vi == "Bố hiểu." and t.uncertain_glosses == ["hiểu"] and t.confidence < 0.3
    assert len(read_log(tmp_path)) == calls
    assert comp.compose([("bố", 0.9), ("hiểu", 0.5)]).source == "fallback"      # fallback không vào cache


def test_api_error_goes_straight_to_fallback(tmp_path: Path) -> None:
    comp, mock = make_composer(tmp_path, faults=["api_error"])
    res = comp.compose(ITEMS)
    assert res.source == "fallback" and mock.calls == 1 and res.attempts == 0
    assert res.errors[0][1] == "llm_http" and read_log(tmp_path)[0]["error_type"] == "llm_http"


def test_invalid_input_gloss_without_tool_validation(tmp_path: Path) -> None:
    """Thí nghiệm B: tắt xác thực đầu ra công cụ -> gloss lạ tới bước ghép câu -> thất bại, fallback."""
    comp, _ = make_composer(tmp_path)
    res = comp.compose([("đồ uống", 0.9), ("bạn", 0.9)])
    assert res.source == "fallback" and not res.schema_valid and res.attempts == 4
    assert {e[1] for e in res.errors} == {"gloss_not_in_vocab"}


def test_cache_persists_to_file(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    c1 = TranslationCache(8, path)
    c1.put("k", SignTranslation.model_validate(tr()))
    c2 = TranslationCache(8, path)
    assert c2.get("k") is not None and len(c2) == 1


def test_compose_rejects_empty(tmp_path: Path) -> None:
    comp, _ = make_composer(tmp_path)
    with pytest.raises(ValueError):
        comp.compose([])


# ---- gom câu --------------------------------------------------------------------------------------

def gp(g: str, end: int) -> GlossPrediction:
    return GlossPrediction(gloss=g, confidence=0.9, window_start_ms=max(0, end - 2667), window_end_ms=end)


def test_buffer_flushes_after_idle() -> None:
    buf = SentenceBuffer(idle_ms=1500)
    buf.add(gp("bạn", 3000))
    buf.add(gp("hiểu", 4000))
    assert buf.poll(5400) is None                 # mới dừng 1.4 s
    buf.mark_activity(5000)                       # tay vẫn đang chuyển động
    assert buf.poll(6400) is None
    out = buf.poll(6600)
    assert out is not None and [p.gloss for p in out] == ["bạn", "hiểu"] and len(buf) == 0
    assert buf.poll(99999) is None


def test_buffer_button_and_cap() -> None:
    buf = SentenceBuffer(max_glosses=3)
    assert buf.flush() is None
    buf.add(gp("một", 3000))
    buf.add(gp("hai", 3500))
    full = buf.add(gp("ba", 4000))
    assert full is not None and len(full) == 3
    buf.add(gp("bốn", 4500))
    assert [p.gloss for p in buf.flush() or []] == ["bốn"]
