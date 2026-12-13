import json
from test_backend import Fake, server, workspace, upload


def test_upload_opens_thread_and_stream_retry_returns_committed_answer(tmp_path):
    fake = Fake()
    with server(tmp_path, fake) as client:
        w = workspace(client)
        doc = upload(
            client, w, "chapter.pdf", "Batch normalization uses batch statistics."
        )
        url = f"{w}/threads/{doc['thread_id']}/messages"
        body = dict(
            question="How does batch normalization work?", client_message_id="one"
        )

        def events():
            res = client.post(url + "/stream", json=body)
            assert res.status_code == 200
            return [json.loads(line) for line in res.text.splitlines()]

        rows = events()
        assert [r["value"] for r in rows if r["type"] == "stage"] == [
            "Preparing question",
            "Searching PDFs",
            "Evaluating passages",
            "Checking evidence",
            "Writing answer",
        ]
        assert rows[-1]["type"] == "complete"
        assert events() == [rows[-1]]
        assert client.get(url).json()[1]["answer"] == rows[-1]["value"]["answer"]
        assert len(client.get(url).json()) == 2
