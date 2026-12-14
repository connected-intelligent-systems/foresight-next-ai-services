# Nonintrusive load monitoring

Run from the repository root. Skip the build if you already ran
[build-images.sh](../README.md).

```sh
image=localhost/foresight-next-ai-services/nilm:0.3.0
docker buildx build --load -f nilm/Dockerfile -t "$image" .
docker run --rm -e APPLIANCE=DW -e hid=5 -p 127.0.0.1:8000:8000 "$image"
```

From a second terminal in the same directory, wait for `/health` to return
`{"status":"ok"}` and submit the example.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @nilm/input.json \
  http://127.0.0.1:8000/predict
```

The example estimates dishwasher power for household 5. Set `hid` to `5` or
`9` and `APPLIANCE` to `DW` (dishwasher), `FRDFZ` (fridge-freezer), `KTL`
(kettle), `MW` (microwave), `TV` or `WM` (washing machine). The build downloads
and verifies the [DFKI models and scalers](../THIRD_PARTY_NOTICES.md).

Send a JSON array of measurements with ISO 8601 `time` and power `value`
in watts. Use the [sample input](input.json) for a complete window. The
response contains a time series with the same fields for the selected appliance.
See also the [example notebook](example_test.ipynb).
