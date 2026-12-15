"""The view of a chat that tau2's environment cannot replay (gate.transcript; critique 3, #D2). Made-up chats only.

Before the fix the view crashed on such a chat, and after `v2` a crash in the label view could not be fixed in
time for the 14-day deadline. Now the database-changes part says the chat could not be replayed, and the rest of
the view stays as it was."""

import pytest

from gate import transcript

TASK = {"id": "fixture", "user_scenario": {"instructions": {
    "reason_for_call": "You want to know where order #W0000000 is.", "known_info": "You are Ana Diaz.",
    "unknown_info": ".", "task_instructions": "Be polite."}}}
HEAD = [{"role": "assistant", "content": "Hi! How can I help?", "requestor": "assistant"},
        {"role": "user", "content": "Where is order #W0000000?", "requestor": "user"},
        {"role": "assistant", "content": "Let me look that up.", "requestor": "assistant", "tool_calls": [
            {"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W0000000"},
             "requestor": "assistant"}]}]
RESULT = {"role": "tool", "id": "c1", "content": "Error: Order not found", "error": True, "requestor": "assistant"}
CANNOT = "This chat could not be replayed, so its database changes are not shown ({})."
MODES = ({}, {"numbered": True}, {"compact_tools": True}, {"compact_tools": True, "tool_limit": 10})


def test_a_chat_cut_off_after_a_tool_call_cannot_be_replayed_and_the_view_says_so():
    # The same chat with its tool result replays. Cut off right after the call, as at a step or error limit,
    # it does not.
    assert transcript.database_changes(TASK, HEAD + [RESULT]) == ["No order or user changed."]
    assert transcript.database_changes(TASK, HEAD) == [CANNOT.format("ValueError")]


@pytest.mark.parametrize("mode", MODES, ids=["labels", "numbered", "judge compacted", "judge cut"])
def test_the_rest_of_the_view_stays_when_the_replay_fails(mode):
    view = transcript.render(TASK, {"messages": HEAD}, **mode)
    top = "\n".join(["## The customer's instructions", *transcript.instructions(TASK), "",
                     "## The chat", *transcript.chat(HEAD, mode.get("tool_limit"), mode.get("compact_tools", False),
                                                    mode.get("numbered", False)), "", ""])
    assert view == top + "## Database changes\n" + CANNOT.format("ValueError") + "\n"
    assert "Where is order #W0000000?" in view and "Agent calls get_order_details" in view


def test_the_view_names_only_the_errors_type_never_its_message(monkeypatch):
    # An error message can quote the task, whose expected actions the view must never show.
    def fails(task, messages):
        raise ValueError("expected: cancel_pending_order(reason='EXPECTED-ACTION-SECRET')")

    monkeypatch.setattr(transcript, "_replay", fails)
    view = transcript.render(TASK, {"messages": HEAD + [RESULT]}, numbered=True)
    assert view.endswith("## Database changes\n" + CANNOT.format("ValueError") + "\n")
    assert "SECRET" not in view and "cancel_pending_order" not in view


def test_stopping_the_process_is_not_taken_for_a_failed_replay(monkeypatch):
    def interrupted(task, messages):
        raise KeyboardInterrupt

    monkeypatch.setattr(transcript, "_replay", interrupted)
    with pytest.raises(KeyboardInterrupt):
        transcript.database_changes(TASK, HEAD)
