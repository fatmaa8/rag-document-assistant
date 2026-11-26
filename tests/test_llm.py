from unittest.mock import MagicMock, patch

from src.llm import generate_answer


@patch("src.llm.get_client")
def test_generate_answer(mock_get_client):
    # Arrange: Prepare a fake LLM response
    mock_create = mock_get_client.return_value.chat.completions.create
    mock_response = MagicMock()
    mock_response.choices[0].message.content = (
        "Artificial Intelligence is technology "
        "that enables machines to perform intelligent tasks."
    )
    mock_create.return_value = mock_response

    # Act: Call the function
    result = generate_answer("What is AI?")

    # Assert: Check the result
    assert isinstance(result, str)
    assert result == (
        "Artificial Intelligence is technology "
        "that enables machines to perform intelligent tasks."
    )

    # Check that the API was called correctly
    mock_create.assert_called_once_with(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": "What is AI?"}],
        temperature=0.7,
        max_completion_tokens=1024,
    )


@patch("src.llm.get_client")
def test_system_prompt_is_sent_first(mock_get_client):
    mock_create = mock_get_client.return_value.chat.completions.create
    mock_create.return_value.choices[0].message.content = "ok"

    generate_answer("Question?", system_prompt="Be brief.")

    messages = mock_create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "Be brief."}
    assert messages[1] == {"role": "user", "content": "Question?"}


def test_missing_key_raises_only_when_used(monkeypatch):
    import src.llm as llm

    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    try:
        llm.get_client()
    except ValueError as error:
        assert "GROQ_API_KEY" in str(error)
    else:
        raise AssertionError("expected ValueError when the key is missing")
