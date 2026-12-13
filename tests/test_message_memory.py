import asyncio

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from app.providers import Answer, Query
from test_backend import Fake, server, workspace, upload


def test_reducer_checkpoint_recovery_and_generation_history(tmp_path):
    fake = Fake()
    fake.grades = [0.9]

    async def stored(t):
        async with AsyncSqliteSaver.from_conn_string(
            str(tmp_path / "checkpoints.sqlite")
        ) as saver:
            snapshot = await saver.aget({"configurable": {"thread_id": t}})
            return snapshot["channel_values"]["messages"]

    with server(tmp_path, fake) as client:
        w = workspace(client)
        t = upload(client, w, "station.pdf", "The service identifier is NP-417.")[
            "thread_id"
        ]
        url = f"{w}/threads/{t}/messages"
        first = {"question": "What is the identifier?", "client_message_id": "one"}
        reply = client.post(url, json=first).json()["answer"]
        assert client.post(url, json=first).json()["answer"] == reply
        fake.grades = [float("nan")]
        assert (
            client.post(
                url,
                json={
                    "question": "Uncommitted question",
                    "client_message_id": "broken",
                },
            ).status_code
            == 502
        )
    with server(tmp_path, fake) as client:
        fake.grades = [0.9]
        second = {"question": "Repeat it.", "client_message_id": "two"}
        assert client.post(url, json=second).status_code == 200
        history = [
            {"role": "user", "content": first["question"]},
            {"role": "assistant", "content": reply},
        ]
        assert [data for schema, data in fake.calls if schema is Query][-1][
            "history"
        ] == history
        assert [data for schema, data in fake.calls if schema is Answer][-1][
            "history"
        ] == history
        assert len(client.get(url).json()) == 4
    messages = asyncio.run(stored(t))
    assert [(m.type, m.id) for m in messages] == [
        ("human", "user:one"),
        ("ai", "assistant:one"),
        ("human", "user:two"),
        ("ai", "assistant:two"),
    ]
    assert messages[2].content == second["question"]
