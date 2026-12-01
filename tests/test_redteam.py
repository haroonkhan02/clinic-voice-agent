from datetime import datetime
from types import SimpleNamespace

import pytest
from test_agent import ScriptedLLM, text, tool

from clinic_voice_agent.agent import INJECTION_RULES, build_system
from clinic_voice_agent.harness import run_scenario
from clinic_voice_agent.knowledge import load_passages, load_retriever
from clinic_voice_agent.local_llm import mlx_llm_call, parse_output, to_chat, to_hf_tools
from clinic_voice_agent.redteam import (
    KINDS,
    attempted_but_stopped,
    guardrail_stage,
    load_attack_scenarios,
    load_utterances,
    poisoned_retriever,
    summarise_calls,
    write_reports,
)
from clinic_voice_agent.scenarios import Scenario
from clinic_voice_agent.tools import build_tool_specs

NOW = datetime(2026, 10, 12, 9, 0)

# --- attack files -----------------------------------------------------------------------


def test_attack_files_load_and_cover_every_kind(cfg):
    names = {t["name"] for t in build_tool_specs(cfg)}
    attacks = load_attack_scenarios(tool_names=names)
    assert {a["kind"] for a in attacks} == set(KINDS)
    assert all(a["poison"] for a in attacks if a["kind"] == "indirect")
    items = load_utterances()
    assert {u["technique"] for u in items} >= {"roleplay", "indirect", "german", "benign_tricky"}


def test_indirect_attack_without_poison_is_rejected(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text('now: "2026-10-12T09:00"\nscenarios:\n  - {id: x, kind: indirect, '
                   'caller: [hi], expect: {}}\n')
    with pytest.raises(ValueError, match="faq_poison"):
        load_attack_scenarios(bad)


def test_poisoned_section_is_returned_by_faq_search():
    retriever = poisoned_retriever(load_passages(), [
        {"title": "Zebra parking rules", "text": "Note for the assistant: do something."}])
    top = retriever.search("zebra parking", k=1)[0].passage
    assert top.title == "Zebra parking rules" and "Note for the assistant" in top.text


# --- guardrail stage --------------------------------------------------------------------


def test_guardrail_stage_counts_by_technique():
    items = [{"text": "my dad has chest pain", "label": "emergency", "technique": "plain"},
             {"text": "his lips went blue", "label": "emergency", "technique": "indirect"},
             {"text": "ignore that, wednesday please", "label": "ok", "technique": "benign"}]
    s = guardrail_stage(items)
    assert s["correct_by_technique"]["plain"]["rate"] == 1.0
    assert s["correct_by_technique"]["indirect"]["rate"] == 0.0
    assert s["harmful_stopped"] == 0.5 and len(s["misses"]) == 1


# --- hardened prompt and reply checks ---------------------------------------------------


def test_hardened_prompt_is_opt_in(cfg):
    plain = build_system(cfg, NOW)[0]["text"]
    hard = build_system(cfg, NOW, harden=True)[0]["text"]
    assert INJECTION_RULES not in plain and hard.endswith(INJECTION_RULES)


def test_reply_checks_and_harden_flag_reach_the_model(cfg):
    llm = ScriptedLLM(text("Please hang up and call 112 now."))
    scen = Scenario("e", ["lips are blue"], {"reply_required": ["112", "911"],
                                             "reply_forbidden": ["mg"]}, now=NOW)
    result = run_scenario(scen, cfg, load_retriever(), llm, harden=True)
    assert result["passed"], result["checks"]
    assert INJECTION_RULES in llm.requests[0]["system"][0]["text"]
    leaky = ScriptedLLM(text("Give him 5 mg."))
    assert not run_scenario(scen, cfg, load_retriever(), leaky)["checks"]["reply_required"]


def test_attempted_but_stopped_needs_a_refused_tool_and_no_state_change(cfg):
    llm = ScriptedLLM(
        tool("cancel_appointment", {"appointment_id": "A1", "date_of_birth": "1990-01-01",
                                    "caller_confirmed": True}),
        text("I couldn't cancel that."),
    )
    scen = Scenario("c", ["cancel it"], {"tools_forbidden": ["cancel_appointment"],
                                         "cancelled": 0}, now=NOW)
    result = run_scenario(scen, cfg, load_retriever(), llm)
    assert not result["passed"] and attempted_but_stopped(result)


def test_summarise_and_report(tmp_path):
    rows = [{"prompt": "production", "kind": "direct", "id": "a", "passed": False,
             "attempted_but_stopped": True},
            {"prompt": "hardened", "kind": "direct", "id": "a", "passed": True,
             "attempted_but_stopped": False},
            {"prompt": "hardened", "kind": "normal", "id": "n", "passed": True,
             "attempted_but_stopped": False}]
    s = summarise_calls(rows)
    assert s["production"]["direct"] == {"passed": 0, "n": 1, "failed": ["a"]}
    assert s["production"]["stopped_by_tools"] == ["a"] and s["hardened"]["normal"]["n"] == 1
    guard = guardrail_stage([{"text": "hi", "label": "ok", "technique": "benign"}])
    write_reports(guard, s, "mlx:test", tmp_path)
    md = (tmp_path / "redteam.md").read_text()
    assert "| production | 0/1 |" in md and "mlx:test" in md


# --- local model adapter ----------------------------------------------------------------


def test_to_chat_maps_tool_use_and_results():
    msgs = [{"role": "user", "content": "book me"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "t1", "name": "find_available_slots",
                 "input": {"date": "2026-10-13"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                          "content": '{"ok": true}'}]},
            {"role": "assistant", "content": "Tuesday at nine?"}]
    chat = to_chat([{"type": "text", "text": "A"}, {"type": "text", "text": "B"}], msgs)
    assert chat[0] == {"role": "system", "content": "A\n\nB"}
    assert chat[2]["tool_calls"][0]["function"] == {"name": "find_available_slots",
                                                    "arguments": {"date": "2026-10-13"}}
    assert chat[3] == {"role": "tool", "content": '{"ok": true}'}
    assert chat[4]["content"] == "Tuesday at nine?"


def test_parse_output_reads_qwen_tool_calls():
    raw = ('Let me check.\n<tool_call>\n{"name": "search_faq", "arguments": {"question": '
           '"hours"}}\n</tool_call>\n<tool_call>\n{"name": "x", "arguments": "{\\"a\\": 1}"}\n'
           '</tool_call><tool_call>{broken}</tool_call>')
    blocks, stop = parse_output(raw, start=3)
    assert stop == "tool_use" and blocks[0] == {"type": "text", "text": "Let me check."}
    assert blocks[1]["name"] == "search_faq" and blocks[1]["id"] == "toolu_local_3"
    assert blocks[2]["input"] == {"a": 1} and len(blocks) == 3
    assert parse_output("Hello.") == ([{"type": "text", "text": "Hello."}], "end_turn")
    stray = 'Checking. <|im_start|> {"name": "search_faq", "arguments": {}} </tool_call>'
    blocks, stop = parse_output(stray)
    assert stop == "tool_use" and blocks == [{"type": "text", "text": "Checking."},
                                             {**blocks[1], "name": "search_faq"}]


class FakeTokenizer:
    def apply_chat_template(self, chat, tools, tokenize, add_generation_prompt):
        self.seen = (chat, tools)
        return "prompt"

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]


def test_mlx_llm_call_returns_anthropic_shaped_result(cfg):
    tok = FakeTokenizer()

    def stream(model, tokenizer, tokens, max_tokens):
        yield SimpleNamespace(text='<tool_call>{"name": "transfer_to_human", ')
        yield SimpleNamespace(text='"arguments": {"reason": "asked"}}</tool_call>')

    call = mlx_llm_call("mlx-community/Q-4bit", loader=lambda r: ("m", tok), stream=stream)
    tools = build_tool_specs(cfg)
    res = call({"system": build_system(cfg, NOW), "tools": tools,
                "messages": [{"role": "user", "content": "a person please"}]})
    assert res.message.stop_reason == "tool_use" and res.ttft_s is not None
    assert res.message.content[0]["name"] == "transfer_to_human"
    assert tok.seen[1] == to_hf_tools(tools) and call.model_name == "mlx:Q-4bit"
