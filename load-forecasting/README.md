# Load forecasting

Run from the repository root. Skip the build if you already ran
[build-images.sh](../README.md).

```sh
image=localhost/foresight-next-ai-services/load-forecasting:0.3.0
docker buildx build --load -f load-forecasting/Dockerfile -t "$image" .
docker run --rm -p 127.0.0.1:8000:8000 "$image"
```

From a second terminal in the same directory, wait for `/health` to return
`{"status":"ok"}` and submit the example.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @load-forecasting/sample_data/example_request.json \
  http://127.0.0.1:8000/forecast
```

Send 168 hourly readings (one week) in watts, indexed by Unix timestamps in
milliseconds UTC as in [example_request.json](sample_data/example_request.json).

The [example response](sample_data/example_response.json) contains 24 hourly
forecasts for each of nine quantiles from 0.025 to 0.975. The response has a
single `quantiles` key. The legacy `n_samples` and `return_samples` query
parameters are ignored.
