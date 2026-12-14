# Wakeup detection

Run from the repository root. Skip the build if you already ran
[build-images.sh](../README.md).

```sh
image=localhost/foresight-next-ai-services/wakeup-detection:0.3.0
docker buildx build --load -f wakeup-detection/Dockerfile -t "$image" .
docker run --rm -p 127.0.0.1:8000:8000 "$image"
```

From a second terminal in the same directory, wait for `/health` to return
`{"status":"ok"}` and submit the example.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @wakeup-detection/res/sample_request.json \
  http://127.0.0.1:8000/estimate
```

Send a JSON object keyed by ISO 8601 timestamps with an offset, containing
power readings in watts. Cover at least 90 minutes with readings close enough
to resample to one-minute intervals. See [sample_request.json](res/sample_request.json).

The response contains `confid_asleep`, `confid_recent_wu` and `confid_awake`
for wake-up after, during and before the given interval, plus `wu_time`.
